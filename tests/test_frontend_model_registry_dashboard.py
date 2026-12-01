"""Streamlit rendering tests for the hydraulic model registry page."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.hydraulic.model_registry import RegistrySnapshot, RegistryVersion


class ModelRegistryDashboardTests(unittest.TestCase):
    def test_registry_versions_and_api_configuration_are_separate(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "5_Model_Registry.py"
        )
        snapshot = RegistrySnapshot(
            model_name="hydraulic-pump-leakage-classifier",
            tracking_uri="sqlite:///fixture",
            champion_version=None,
            latest_registered_version="1",
            versions=(
                RegistryVersion(
                    version="1",
                    model_family="random_forest",
                    run_id="fixture-run-id",
                    creation_timestamp="2026-11-12T10:27:47+00:00",
                    registry_status="READY",
                    lifecycle_status="Registered",
                    artifact_source="runs:/fixture-run-id/model",
                    artifact_available=True,
                    artifact_status="Model and evaluation artifacts available",
                    comparison_id="fixture-comparison",
                    artifact_sha256="fixture-sha256",
                ),
            ),
        )
        api_artifact = {
            "comparison_id": "fixture-comparison",
            "model_family": "random_forest",
            "path": "models/hydraulic/random_forest.joblib",
            "artifact_sha256": "fixture-sha256",
            "version": None,
            "status": "configured default; runtime deployment not verified",
        }
        with (
            patch(
                "src.hydraulic.model_registry.read_model_registry",
                return_value=snapshot,
            ),
            patch(
                "src.hydraulic.model_registry.configured_api_artifact",
                return_value=api_artifact,
            ),
            patch(
                "src.hydraulic.model_registry.api_default_registry_version",
                return_value="1",
            ),
            patch(
                "frontend.api_client.APIClient.model_info",
                return_value={
                    "model": "RandomForestClassifier",
                    "feature_count": 112,
                    "decision_threshold": 0.13628977735799333,
                },
            ),
            patch(
                "src.hydraulic.model_registry.read_registry_audit_history",
                return_value=[],
            ),
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()

        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertEqual(len(app.dataframe), 1)
        row = app.dataframe[0].value.iloc[0]
        self.assertEqual(row["Version"], "1")
        self.assertEqual(row["Run ID"], "fixture-run-id")
        self.assertEqual(row["Artifact available"], True)
        self.assertIn("Version 1", [metric.value for metric in app.metric])
        warnings = "\n".join(item.value for item in app.warning)
        self.assertIn("does not expose", warnings)
        self.assertIn("does not change", warnings)


if __name__ == "__main__":
    unittest.main()
