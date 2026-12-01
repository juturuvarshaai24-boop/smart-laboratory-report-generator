"""Integration rendering tests for the unified MLOps overview."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.hydraulic.concept_drift import (
    ConceptDriftEvaluation,
    ConceptWindowMetrics,
    FeatureLabelAssociation,
    RetrospectiveConceptAnalysis,
    SyntheticConceptAnalysis,
)
from src.hydraulic.drift import DriftAnalysis
from src.hydraulic.governance import GovernanceSnapshot
from src.hydraulic.model_registry import RegistrySnapshot, RegistryVersion
from src.hydraulic.performance import (
    PerformanceEvaluation,
    calculate_performance_metrics,
    compare_performance_metrics,
)


def _performance_evaluation() -> PerformanceEvaluation:
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.2, 0.9, 0.3]
    baseline = calculate_performance_metrics(
        labels,
        [0, 0, 1, 0],
        probabilities=probabilities,
        threshold=0.5,
    )
    current = calculate_performance_metrics(
        labels,
        [0, 0, 1, 1],
        probabilities=probabilities,
        threshold=0.5,
    )
    from src.hydraulic.config import ACTIVE_COMPARISON_ID, ACTIVE_MODEL_FAMILY
    from src.hydraulic.data import ARCHIVE_SHA256, DATASET_DOI, DATASET_NAME
    from src.hydraulic.performance import TEST_DATA_CATEGORY

    return PerformanceEvaluation(
        comparison_id=ACTIVE_COMPARISON_ID,
        model_family=ACTIVE_MODEL_FAMILY,
        dataset_name=DATASET_NAME,
        dataset_doi=DATASET_DOI,
        archive_sha256=ARCHIVE_SHA256,
        data_category=TEST_DATA_CATEGORY,
        split_name="test",
        cycle_id_start=1935,
        cycle_id_end=2205,
        test_used_for_model_or_threshold_selection=False,
        evaluation_timestamp=datetime(2026, 11, 29, tzinfo=UTC),
        positive_class_definition="Label 1 = pump leakage present.",
        averaging_strategy="Binary metrics use label 1 as positive.",
        baseline=baseline,
        current=current,
        comparisons=compare_performance_metrics(baseline, current),
    )


def _concept_evaluation(performance: PerformanceEvaluation) -> ConceptDriftEvaluation:
    metrics = performance.current
    association = FeatureLabelAssociation(
        feature_name="PS1__mean",
        cutpoint=1.0,
        high_count=2,
        high_positive_rate=0.5,
        high_positive_rate_interval=(0.1, 0.9),
        low_count=2,
        low_positive_rate=0.5,
        low_positive_rate_interval=(0.1, 0.9),
        high_minus_low_rate=0.0,
    )

    def window(name: str, category: str) -> ConceptWindowMetrics:
        return ConceptWindowMetrics(
            window_name=name,
            data_category=category,
            dataset_id="fixture-dataset",
            cycle_id_start=1935,
            cycle_id_end=2205,
            metrics=metrics,
            positive_prevalence=0.5,
            positive_prevalence_interval=(0.15, 0.85),
            accuracy_interval=(0.2, 1.0),
            precision_interval=(0.1, 1.0),
            recall_interval=(0.1, 1.0),
            positive_score_mean=0.8,
            negative_score_mean=0.2,
            conditional_score_separation=0.6,
            feature_label_association=association,
        )

    reference = window("Reference", "Retrospective chronological benchmark data")
    synthetic = window("Synthetic", "Synthetic controlled concept drift")
    return ConceptDriftEvaluation(
        comparison_id=performance.comparison_id,
        model_family=performance.model_family,
        dataset_name=performance.dataset_name,
        dataset_doi=performance.dataset_doi,
        archive_sha256=performance.archive_sha256,
        evaluation_timestamp=datetime(2026, 11, 29, tzinfo=UTC),
        test_cycle_id_start=1935,
        test_cycle_id_end=2205,
        test_sample_count=4,
        test_used_for_model_or_threshold_selection=False,
        positive_class_definition="Label 1 = pump leakage present.",
        decision_threshold=0.5,
        retrospective=RetrospectiveConceptAnalysis(
            status="INSUFFICIENT EVIDENCE",
            dataset_category="Retrospective chronological benchmark data",
            dataset_id="fixture-dataset",
            windows=(reference, synthetic),
            support_note="Fixture support note",
            windowing_method="Chronological",
        ),
        synthetic=SyntheticConceptAnalysis(
            status="CONTROLLED DEMONSTRATION",
            dataset_id="fixture-synthetic",
            reference=reference,
            synthetic=synthetic,
            feature_name="PS1__mean",
            feature_cutpoint=1.0,
            flipped_negative_to_positive=1,
            flipped_positive_to_negative=0,
            affected_sample_count=1,
            random_seed=20261129,
            flip_fraction=0.4,
            input_features_unchanged=True,
            prevalence_change=0.25,
            intervention_description="Fixture relationship intervention",
        ),
    )


class OverviewDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page_path = (
            Path(__file__).resolve().parents[1]
            / "frontend"
            / "pages"
            / "1_Overview.py"
        )
        self.registry = RegistrySnapshot(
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
        self.tracking = {
            "tracking_uri": "sqlite:///fixture",
            "experiment": {
                "name": "hydraulic-pump-comparison",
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
        self.api_artifact = {
            "comparison_id": "fixture-comparison",
            "model_family": "random_forest",
            "path": "models/hydraulic/random_forest.joblib",
            "artifact_sha256": "fixture-sha256",
            "version": None,
            "status": "configured default; runtime deployment not verified",
        }

    def _render(self, session_state: dict | None = None):
        patches = (
            patch(
                "frontend.api_client.APIClient.health",
                return_value={"status": "healthy"},
            ),
            patch(
                "frontend.api_client.APIClient.model_info",
                return_value={
                    "model": "RandomForestClassifier",
                    "feature_count": 112,
                    "decision_threshold": 0.136,
                },
            ),
            patch(
                "frontend.tracking_client.read_tracking_overview",
                return_value=self.tracking,
            ),
            patch(
                "src.hydraulic.model_registry.read_model_registry",
                return_value=self.registry,
            ),
            patch(
                "src.hydraulic.model_registry.configured_api_artifact",
                return_value=self.api_artifact,
            ),
            patch(
                "src.hydraulic.model_registry.api_default_registry_version",
                return_value="1",
            ),
            patch(
                "src.hydraulic.model_registry.read_registry_audit_history",
                return_value=[
                    {
                        "sequence": 1,
                        "timestamp_utc": "2026-11-29T12:00:00+00:00",
                        "action": "promotion",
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
                ],
            ),
            patch(
                "src.hydraulic.governance.read_governance_snapshot",
                return_value=GovernanceSnapshot((), (), True),
            ),
        )
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patches[5],
            patches[6],
            patches[7],
        ):
            app = AppTest.from_file(str(self.page_path), default_timeout=45)
            if session_state:
                for key, value in session_state.items():
                    app.session_state[key] = value
            return app.run()

    def test_overview_integrates_live_api_mlflow_registry_and_audit(self) -> None:
        app = self._render()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        metrics = [item.value for item in app.metric]
        self.assertIn("Healthy", metrics)
        self.assertIn("FINISHED", metrics)
        self.assertIn("Serving model identity not verified", metrics)
        health_latency = next(
            item.value for item in app.metric if item.label == "Health request latency"
        )
        self.assertTrue(health_latency.endswith(" ms"))
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("Model and evaluation artifacts available", captions)
        self.assertIn("repository default artifact hash match", captions.lower())
        self.assertIn("not live production performance", captions.lower())
        self.assertIn("fixture-actor", str(app.dataframe[-1].value.to_dict()))
        self.assertEqual(len(app.get("plotly_chart")), 1)

    def test_overview_shows_session_monitoring_with_provenance(self) -> None:
        performance = _performance_evaluation()
        drift = DriftAnalysis(
            reference_dataset_id="reference-fixture",
            comparison_dataset_id="comparison-fixture",
            reference_data_category="Reference training data",
            comparison_data_category="Retrospective chronological benchmark data",
            reference_sample_count=100,
            comparison_sample_count=25,
            block_size=60,
            bootstrap_replicates=99,
            random_seed=20261129,
            fdr_alpha=0.05,
            alert_quantile=0.99,
            features=(),
            calibration_note="Fixture calibration note",
        )
        app = self._render(
            {
                "hydraulic_performance_evaluation": performance,
                "hydraulic_drift_analysis": drift,
                "hydraulic_concept_drift_evaluation": _concept_evaluation(
                    performance
                ),
            }
        )
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        labels = [item.label for item in app.metric]
        self.assertIn("Retrospective test accuracy", labels)
        self.assertIn("Input drift · offline result", labels)
        self.assertIn("Retrospective concept drift", labels)
        captions = "\n".join(item.value for item in app.caption)
        self.assertIn("Synthetic controlled concept drift", captions)
        self.assertIn("no production labels", captions)

    def test_expected_service_errors_render_without_crashing(self) -> None:
        from frontend.api_client import APIUnavailableError
        from frontend.tracking_client import TrackingUnavailableError
        from src.hydraulic.model_registry import ModelRegistryError

        with (
            patch(
                "frontend.api_client.APIClient.health",
                side_effect=APIUnavailableError("API offline"),
            ),
            patch(
                "frontend.api_client.APIClient.model_info",
                side_effect=APIUnavailableError("API offline"),
            ),
            patch(
                "frontend.tracking_client.read_tracking_overview",
                side_effect=TrackingUnavailableError("MLflow offline"),
            ),
            patch(
                "src.hydraulic.model_registry.read_model_registry",
                side_effect=ModelRegistryError("Registry offline"),
            ),
            patch(
                "src.hydraulic.model_registry.configured_api_artifact",
                return_value=self.api_artifact,
            ),
            patch(
                "src.hydraulic.model_registry.read_registry_audit_history",
                side_effect=ModelRegistryError("Audit unavailable"),
            ),
            patch(
                "src.hydraulic.governance.read_governance_snapshot",
                return_value=GovernanceSnapshot((), (), True),
            ),
        ):
            app = AppTest.from_file(str(self.page_path), default_timeout=45).run()
        self.assertFalse(app.exception, [str(error) for error in app.exception])
        warnings = "\n".join(item.value for item in app.warning)
        self.assertIn("API offline", warnings)
        self.assertIn("MLflow offline", warnings)
        self.assertIn("Registry offline", warnings)
        self.assertIn("Audit unavailable", warnings)
        self.assertIn("Serving model identity not verified", [m.value for m in app.metric])


if __name__ == "__main__":
    unittest.main()
