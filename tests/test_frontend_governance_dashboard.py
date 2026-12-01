"""Streamlit rendering tests for the model-governance workflow."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.hydraulic.governance import (
    ApprovalRequest,
    GovernanceSnapshot,
)
from src.hydraulic.mlflow_tracking import REGISTERED_MODEL_NAME
from src.hydraulic.model_registry import RegistrySnapshot, RegistryVersion


def _registry() -> RegistrySnapshot:
    versions = tuple(
        RegistryVersion(
            version=str(number),
            model_family="random_forest",
            run_id=f"run-{number}",
            creation_timestamp=f"2026-11-30T12:0{number}:00+00:00",
            registry_status="READY",
            lifecycle_status="Registered",
            artifact_source=f"runs:/run-{number}/model",
            artifact_available=True,
            artifact_status="Model and evaluation artifacts available",
            comparison_id=f"comparison-{number}",
            artifact_sha256=f"digest-{number}",
        )
        for number in range(1, 4)
    )
    return RegistrySnapshot(
        model_name=REGISTERED_MODEL_NAME,
        tracking_uri="sqlite:///fixture",
        champion_version=None,
        latest_registered_version="3",
        versions=versions,
    )


def _event(
    sequence: int,
    action: str,
    *,
    request_id: str | None = None,
    authorization_id: str | None = None,
    source_registry_sequence: int | None = None,
) -> dict:
    return {
        "sequence": sequence,
        "event_id": f"event-{sequence}",
        "timestamp_utc": f"2026-11-30T12:0{sequence}:00+00:00",
        "actor": "local-reviewer",
        "action": action,
        "model_name": REGISTERED_MODEL_NAME,
        "version": str(min(sequence, 3)),
        "reason": "Technical review and compatibility assessment.",
        "comments": "Fixture event comments.",
        "approval_request_id": request_id,
        "authorization_id": authorization_id,
        "source_registry_sequence": source_registry_sequence,
        "previous_hash": f"previous-{sequence}",
        "event_hash": f"hash-{sequence}",
    }


class GovernanceDashboardTests(unittest.TestCase):
    def test_dashboard_renders_approval_authorization_and_audit_sections(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "7_Governance.py"
        )
        requests = (
            ApprovalRequest(
                request_id="request-pending",
                model_name=REGISTERED_MODEL_NAME,
                version="1",
                requester="different-requester",
                requested_at_utc="2026-11-30T12:01:00+00:00",
                reason="Pending review rationale.",
                status="pending",
                reviewer=None,
                reviewed_at_utc=None,
                comments=None,
            ),
            ApprovalRequest(
                request_id="request-approved",
                model_name=REGISTERED_MODEL_NAME,
                version="2",
                requester="requester-two",
                requested_at_utc="2026-11-30T12:02:00+00:00",
                reason="Approved review rationale.",
                status="approved",
                reviewer="reviewer-two",
                reviewed_at_utc="2026-11-30T12:03:00+00:00",
                comments="Approved after review.",
            ),
            ApprovalRequest(
                request_id="request-rejected",
                model_name=REGISTERED_MODEL_NAME,
                version="3",
                requester="requester-three",
                requested_at_utc="2026-11-30T12:04:00+00:00",
                reason="Rejected review rationale.",
                status="rejected",
                reviewer="reviewer-three",
                reviewed_at_utc="2026-11-30T12:05:00+00:00",
                comments="Evidence was insufficient.",
            ),
        )
        governance = GovernanceSnapshot(
            approval_requests=requests,
            events=(
                _event(1, "approval_requested", request_id="request-pending"),
                _event(2, "approval_requested", request_id="request-approved"),
                _event(3, "approval_granted", request_id="request-approved"),
                _event(
                    4,
                    "deployment_authorization_granted",
                    request_id="request-approved",
                    authorization_id="authorization-granted",
                ),
                _event(
                    5,
                    "deployment_authorization_denied",
                    authorization_id="authorization-denied",
                ),
            ),
            audit_verified=True,
        )
        registry_event = {
            "sequence": 1,
            "timestamp_utc": "2026-11-30T12:00:00+00:00",
            "actor": "registry-actor",
            "action": "promotion",
            "model_name": REGISTERED_MODEL_NAME,
            "version": "1",
            "prior_champion_version": None,
            "champion_version": "1",
            "run_id": "run-1",
            "artifact_sha256": "digest-1",
            "previous_event_hash": "",
            "event_hash": "legacy-hash",
        }
        with (
            patch(
                "src.hydraulic.governance.current_governance_actor",
                return_value="local-reviewer",
            ),
            patch(
                "src.hydraulic.governance.read_governance_snapshot",
                return_value=governance,
            ),
            patch(
                "src.hydraulic.model_registry.read_model_registry",
                return_value=_registry(),
            ),
            patch(
                "src.hydraulic.model_registry.read_registry_audit_history",
                return_value=[registry_event],
            ),
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()

        self.assertFalse(app.exception, [str(error) for error in app.exception])
        request_table = app.dataframe[1].value
        self.assertEqual(
            list(request_table["Status"]),
            ["Pending", "Approved", "Rejected"],
        )
        self.assertEqual(len(app.dataframe), 4)
        authorization_table = app.dataframe[2].value
        self.assertEqual(set(authorization_table["Decision"]), {"Granted", "Denied"})
        audit_table = app.dataframe[3].value
        self.assertIn("legacy-registry-1-legacy-hash", set(audit_table["Event ID"]))
        warnings = "\n".join(item.value for item in app.warning)
        self.assertIn("Local single-user demonstration", warnings)
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("does not deploy", captions.lower())


if __name__ == "__main__":
    unittest.main()
