"""Tests for MLflow details and governance audit dashboard integrations."""

from __future__ import annotations

import os
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from src.hydraulic.governance import GovernanceSnapshot
from src.hydraulic.mlflow_tracking import EXPERIMENT_NAME
from src.hydraulic.model_registry import RegistrySnapshot


class TrackingDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tracking_snapshot = {
            "tracking_uri": "sqlite:///fixture",
            "experiment": {
                "name": EXPERIMENT_NAME,
                "experiment_id": "1",
                "lifecycle_stage": "active",
            },
            "runs": [
                {
                    "run_id": "fixture-run-id",
                    "run_name": "fixture-run",
                    "status": "FINISHED",
                    "start_time": 1794479263548,
                    "end_time": 1794479264548,
                    "candidate": "random_forest",
                    "comparison_id": "fixture-comparison",
                    "metrics": {
                        "test.threshold_0_5.accuracy": 0.9,
                        "test.threshold_0_5.f1": 0.8,
                    },
                    "parameters": {"n_estimators": "100"},
                    "artifacts": ["model/random_forest.joblib"],
                }
            ],
        }

    def test_tracking_client_reads_end_time_parameters_and_artifact_paths(self) -> None:
        from frontend import tracking_client

        run = SimpleNamespace(
            info=SimpleNamespace(
                run_id="fixture-run-id",
                run_name="fixture-run",
                status="FINISHED",
                start_time=1794479263548,
                end_time=1794479264548,
            ),
            data=SimpleNamespace(
                tags={"candidate": "random_forest", "comparison_id": "fixture-id"},
                metrics={"test.threshold_0_5.accuracy": 0.9},
                params={"n_estimators": "100"},
            ),
        )
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(
            name=EXPERIMENT_NAME,
            experiment_id="1",
            lifecycle_stage="active",
        )
        client.search_runs.return_value = [run]
        client.list_artifacts.side_effect = [
            [SimpleNamespace(path="model", is_dir=True)],
            [SimpleNamespace(path="model/random_forest.joblib", is_dir=False)],
        ]
        client.search_registered_models.return_value = []

        with (
            TemporaryDirectory() as temporary,
            patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "sqlite:///fixture"}),
            patch.object(tracking_client, "PROJECT_ROOT", Path(temporary)),
            patch(
                "frontend.tracking_client.resolve_tracking_uri",
                return_value="sqlite:///fixture",
            ),
            patch(
                "frontend.tracking_client.MlflowClient",
                return_value=client,
            ),
        ):
            result = tracking_client.read_tracking_overview()

        saved_run = result["runs"][0]
        self.assertEqual(saved_run["end_time"], 1794479264548)
        self.assertEqual(saved_run["parameters"], {"n_estimators": "100"})
        self.assertEqual(saved_run["artifacts"], ["model/random_forest.joblib"])
        client.list_artifacts.assert_any_call("fixture-run-id", None)
        client.list_artifacts.assert_any_call("fixture-run-id", "model")

    def test_experiments_page_explains_initialized_empty_experiment(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "6_Experiments.py"
        )
        empty_snapshot = {
            **self.tracking_snapshot,
            "runs": [],
        }
        with patch(
            "frontend.tracking_client.read_tracking_overview",
            return_value=empty_snapshot,
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()

        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertTrue(
            any(
                "exists but has no runs" in item.value
                for item in app.info
            )
        )
        captions = "\n".join(item.value for item in app.caption).lower()
        self.assertIn("does not import historical runs", captions)
        self.assertIn("validated saved comparison", captions)

    def test_experiments_page_renders_run_metadata_and_artifact_paths(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "6_Experiments.py"
        )
        with patch(
            "frontend.tracking_client.read_tracking_overview",
            return_value=self.tracking_snapshot,
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        dataframe = app.dataframe[0].value
        self.assertEqual(dataframe.iloc[0]["Run ID"], "fixture-run-id")
        self.assertEqual(
            dataframe.iloc[0]["Completed (UTC)"],
            datetime.fromtimestamp(1794479264548 / 1000, tz=UTC).isoformat(),
        )
        self.assertEqual(dataframe.iloc[0]["Parameters"], 1)
        self.assertEqual(dataframe.iloc[0]["Artifacts"], 1)
        self.assertIn("model/random_forest.joblib", [item.value for item in app.code])
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("not live production", captions.lower())

    def test_governance_page_renders_verified_local_events_and_limits(self) -> None:
        page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "7_Governance.py"
        )
        event = {
            "sequence": 1,
            "timestamp_utc": "2026-11-29T12:00:00+00:00",
            "action": "promote",
            "actor": "fixture-actor",
            "model_name": "hydraulic-pump-leakage-classifier",
            "version": "1",
            "prior_champion_version": None,
            "champion_version": "1",
            "run_id": "fixture-run-id",
            "artifact_sha256": "fixture-sha256",
            "previous_event_hash": "",
            "event_hash": "fixture-event-hash",
        }
        registry = RegistrySnapshot(
            model_name="hydraulic-pump-leakage-classifier",
            tracking_uri="sqlite:///fixture",
            champion_version="1",
            latest_registered_version="1",
            versions=(),
        )
        with (
            patch(
                "src.hydraulic.model_registry.read_registry_audit_history",
                return_value=[event],
            ),
            patch(
                "src.hydraulic.governance.read_governance_snapshot",
                return_value=GovernanceSnapshot((), (), True),
            ),
            patch(
                "src.hydraulic.governance.current_governance_actor",
                return_value="local-actor",
            ),
            patch(
                "src.hydraulic.model_registry.read_model_registry",
                return_value=registry,
            ),
        ):
            app = AppTest.from_file(str(page_path), default_timeout=45).run()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        self.assertIn("fixture-actor", str(app.dataframe[0].value.to_dict()))
        self.assertTrue(
            any(
                "event chain verified" in item.value.lower()
                for item in app.success
            )
        )
        markdown = " ".join(
            " ".join(item.value.split()) for item in app.markdown
        ).lower()
        warning = " ".join(item.value.lower() for item in app.warning)
        self.assertIn("not an authenticated user", warning)
        self.assertIn(
            "not legal compliance or enterprise-grade security",
            markdown,
        )


if __name__ == "__main__":
    unittest.main()
