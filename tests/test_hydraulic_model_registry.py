"""Tests for guarded hydraulic registry version management."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
from mlflow.exceptions import MlflowException

from src.hydraulic.governance import (
    read_governance_snapshot,
    request_model_approval,
)
from src.hydraulic.model_registry import (
    CHAMPION_ALIAS,
    FEATURE_NAMES,
    REGISTERED_MODEL_NAME,
    ModelRegistryError,
    compare_registry_versions,
    promote_model_version,
    read_model_registry,
    read_registry_audit_history,
    rollback_model_version,
    validate_version_for_promotion,
)


class CompatibleEstimator:
    """Small picklable stand-in with the hydraulic inference contract."""

    def __init__(self) -> None:
        self.n_features_in_ = len(FEATURE_NAMES)
        self.feature_names_in_ = np.asarray(FEATURE_NAMES)

    def predict_proba(self, features):
        return np.tile([0.75, 0.25], (len(features), 1))


class FakeRegistryClient:
    def __init__(self, versions, artifacts, runs):
        self.versions = {str(version.version): version for version in versions}
        self.artifacts = artifacts
        self.runs = runs
        self.aliases: dict[str, str] = {}
        self.alias_updates: list[str] = []

    def search_registered_models(self):
        return [
            SimpleNamespace(
                name="hydraulic-pump-leakage-classifier",
                aliases=dict(self.aliases),
            )
        ]

    def search_model_versions(self, filter_string):
        return list(self.versions.values())

    def get_model_version(self, model_name, version):
        try:
            return self.versions[str(version)]
        except KeyError as exc:
            raise MlflowException(f"Unknown version {version}") from exc

    def get_model_version_by_alias(self, model_name, alias):
        if alias not in self.aliases:
            raise MlflowException(f"Alias {alias} does not exist")
        return self.versions[self.aliases[alias]]

    def get_run(self, run_id):
        return self.runs[run_id]

    def list_artifacts(self, run_id, path=None):
        prefix = f"{path}/" if path else ""
        return [
            SimpleNamespace(path=item, is_dir=False)
            for item in self.artifacts.get(run_id, {})
            if item.startswith(prefix) and item.count("/") == prefix.count("/")
        ]

    def download_artifacts(self, run_id, path):
        try:
            return str(self.artifacts[run_id][path])
        except KeyError as exc:
            raise MlflowException(f"Missing artifact {path}") from exc

    def set_registered_model_alias(self, model_name, alias, version):
        self.aliases[alias] = str(version)
        self.alias_updates.append(str(version))

    def delete_registered_model_alias(self, model_name, alias):
        self.aliases.pop(alias, None)


def saved_comparison(family: str, *, cycles=(1935, 2205), sample_count=271):
    results = {}
    for candidate in ("random_forest", "logistic_regression"):
        results[candidate] = {
            "test": {
                "threshold_0_5": {
                    "accuracy": 0.9 if candidate == "random_forest" else 0.8,
                    "precision": 0.85,
                    "recall": 0.9,
                    "f1": 0.875,
                    "roc_auc": 0.94,
                    "decision_threshold": 0.5,
                    "cycle_count": sample_count,
                    "class_counts": {"0": 107, "1": 164},
                    "confusion_matrix": [[100, 7], [20, 144]],
                },
                "validation_tuned_threshold": {
                    "accuracy": 0.92,
                    "precision": 0.91,
                    "recall": 0.93,
                    "f1": 0.92,
                    "roc_auc": 0.94,
                    "decision_threshold": 0.2,
                    "cycle_count": sample_count,
                    "class_counts": {"0": 107, "1": 164},
                    "confusion_matrix": [[99, 8], [11, 153]],
                },
            }
        }
    return {
        "comparison_id": f"comparison-{family}",
        "archive_sha256": (
            "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
        ),
        "dataset_doi": "10.24432/C5CW21",
        "test_used_for_selection": False,
        "candidate_results": results,
        "class_distributions": {
            "test": {
                "cycle_id_range": list(cycles),
                "sample_count": sample_count,
                "binary_class_counts": {"0": 107, "1": 164},
            }
        },
    }


class RegistryFixture:
    def __init__(self, root: Path, *, include_model=True, digest_override=None):
        self.root = root
        self.run_ids = ("run-rf", "run-lr")
        self.versions = []
        self.runs = {}
        self.artifacts = {}
        for number, family, run_id in (
            ("1", "random_forest", "run-rf"),
            ("2", "logistic_regression", "run-lr"),
        ):
            run_dir = root / run_id
            run_dir.mkdir()
            estimator_path = run_dir / f"{family}.joblib"
            joblib.dump(CompatibleEstimator(), estimator_path)
            digest = hashlib.sha256(estimator_path.read_bytes()).hexdigest()
            if digest_override and number == "1":
                digest = digest_override
            comparison_path = run_dir / "comparison.json"
            comparison = saved_comparison(family)
            comparison["comparison_id"] = f"comparison-{number}"
            comparison["feature_count"] = len(FEATURE_NAMES)
            comparison["model_input_features"] = list(FEATURE_NAMES)
            comparison_path.write_text(json.dumps(comparison), encoding="utf-8")
            metadata_path = run_dir / "comparison_metadata.json"
            metadata_path.write_text("{}", encoding="utf-8")
            self.artifacts[run_id] = {}
            if include_model or number != "1":
                self.artifacts[run_id][f"model/{family}.joblib"] = estimator_path
            self.artifacts[run_id]["model/MLmodel"] = run_dir / "MLmodel"
            self.artifacts[run_id]["comparison/comparison.json"] = comparison_path
            self.artifacts[run_id][
                "comparison/comparison_metadata.json"
            ] = metadata_path
            self.runs[run_id] = SimpleNamespace(
                info=SimpleNamespace(status="FINISHED"),
                data=SimpleNamespace(
                    tags={
                        "candidate": family,
                        "comparison_id": f"comparison-{number}",
                        "model_artifact_sha256": hashlib.sha256(
                            estimator_path.read_bytes()
                        ).hexdigest(),
                    }
                ),
            )
            self.versions.append(
                SimpleNamespace(
                    version=number,
                    run_id=run_id,
                    source=f"runs:/{run_id}/model",
                    status="READY",
                    current_stage="None",
                    creation_timestamp=1794479267000 + int(number),
                    tags={
                        "model_family": family,
                        "comparison_id": f"comparison-{number}",
                        "model_artifact_sha256": digest,
                    },
                )
            )
        self.client = FakeRegistryClient(
            self.versions,
            self.artifacts,
            self.runs,
        )


class ModelRegistryReadTests(unittest.TestCase):
    def test_listing_uses_real_version_metadata_and_artifact_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = RegistryFixture(Path(temporary))
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ):
                snapshot = read_model_registry(
                    project_root=Path(temporary),
                    tracking_uri="sqlite:///fixture",
                )

        self.assertEqual(snapshot.latest_registered_version, "2")
        self.assertIsNone(snapshot.champion_version)
        self.assertEqual([item.run_id for item in snapshot.versions], ["run-rf", "run-lr"])
        self.assertEqual(snapshot.versions[0].model_family, "random_forest")
        self.assertEqual(snapshot.versions[0].registry_status, "READY")
        self.assertEqual(snapshot.versions[0].lifecycle_status, "Registered")
        self.assertTrue(snapshot.versions[0].artifact_available)
        self.assertEqual(
            snapshot.versions[0].artifact_status,
            "Model and evaluation artifacts available",
        )

    def test_missing_model_artifact_is_reported_as_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = RegistryFixture(Path(temporary), include_model=False)
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ):
                snapshot = read_model_registry(project_root=Path(temporary))

        self.assertFalse(snapshot.versions[0].artifact_available)
        self.assertIn("model/random_forest.joblib", snapshot.versions[0].artifact_status)

    def test_versions_compare_only_saved_same_partition_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = RegistryFixture(Path(temporary))
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ):
                comparison = compare_registry_versions(
                    ["1", "2"],
                    project_root=Path(temporary),
                )

        self.assertEqual(comparison.test_cycle_range, (1935, 2205))
        self.assertEqual(comparison.test_sample_count, 271)
        self.assertEqual(comparison.test_class_counts, (107, 164))
        self.assertEqual(
            [evaluation.metrics["accuracy"] for evaluation in comparison.evaluations],
            [0.9, 0.8],
        )

    def test_versions_with_different_test_windows_cannot_be_compared(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = RegistryFixture(Path(temporary))
            lr_path = fixture.artifacts["run-lr"]["comparison/comparison.json"]
            comparison = json.loads(lr_path.read_text(encoding="utf-8"))
            comparison["class_distributions"]["test"]["cycle_id_range"] = [1900, 2170]
            lr_path.write_text(json.dumps(comparison), encoding="utf-8")
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ), self.assertRaisesRegex(ModelRegistryError, "same held-out"):
                compare_registry_versions(
                    ["1", "2"],
                    project_root=Path(temporary),
                )


class ModelRegistryPromotionTests(unittest.TestCase):
    def test_missing_registry_actions_table_keeps_governance_history_readable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = RegistryFixture(root)
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ):
                request = request_model_approval(
                    REGISTERED_MODEL_NAME,
                    "1",
                    "Review the registered model version.",
                    actor="requester",
                    project_root=root,
                )

            governance_before = read_governance_snapshot(project_root=root)
            registry_events = read_registry_audit_history(project_root=root)
            governance = read_governance_snapshot(project_root=root)
            audit_db = root / "reports" / "hydraulic" / "model_registry_audit.sqlite3"
            connection = sqlite3.connect(audit_db)
            try:
                registry_table = connection.execute(
                    """
                    SELECT 1 FROM sqlite_master
                    WHERE type = 'table' AND name = 'registry_actions'
                    """
                ).fetchone()
            finally:
                connection.close()

        self.assertEqual(registry_events, [])
        self.assertEqual(len(governance.approval_requests), 1)
        self.assertEqual(governance.approval_requests[0].request_id, request.request_id)
        self.assertEqual(governance.approval_requests, governance_before.approval_requests)
        self.assertEqual(governance.events, governance_before.events)
        self.assertEqual(
            [event["action"] for event in governance.events],
            ["approval_requested"],
        )
        self.assertTrue(governance.audit_verified)
        self.assertIsNone(registry_table)

    def test_artifact_digest_mismatch_blocks_promotion_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = RegistryFixture(Path(temporary), digest_override="wrong")
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ), self.assertRaisesRegex(ModelRegistryError, "SHA-256"):
                validate_version_for_promotion(
                    "1",
                    project_root=Path(temporary),
                )

    def test_missing_model_artifact_blocks_promotion_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = RegistryFixture(Path(temporary), include_model=False)
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ), self.assertRaisesRegex(ModelRegistryError, "artifact"):
                validate_version_for_promotion(
                    "1",
                    project_root=Path(temporary),
                )

    def test_wrong_confirmation_does_not_change_alias_or_write_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = RegistryFixture(root)
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ), self.assertRaisesRegex(ModelRegistryError, "Confirmation"):
                promote_model_version(
                    "1",
                    confirmation="PROMOTE 2",
                    project_root=root,
                    actor="reviewer",
                )
            self.assertEqual(fixture.client.aliases, {})
            self.assertEqual(read_registry_audit_history(project_root=root), [])

    def test_successful_promotion_rollback_and_hash_chained_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = RegistryFixture(root)
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ):
                promoted = promote_model_version(
                    "1",
                    confirmation="PROMOTE 1",
                    project_root=root,
                    actor="reviewer",
                )
                self.assertEqual(fixture.client.aliases[CHAMPION_ALIAS], "1")
                promoted_snapshot = read_model_registry(project_root=root)
                self.assertEqual(promoted_snapshot.champion_version, "1")
                self.assertEqual(
                    promoted_snapshot.versions[0].lifecycle_status,
                    "Promoted (champion alias)",
                )
                promoted_second = promote_model_version(
                    "2",
                    confirmation="PROMOTE 2",
                    project_root=root,
                    actor="reviewer",
                )
                self.assertEqual(fixture.client.aliases[CHAMPION_ALIAS], "2")
                rolled_back = rollback_model_version(
                    "1",
                    confirmation="ROLLBACK 1",
                    project_root=root,
                    actor="reviewer",
                )
                self.assertEqual(fixture.client.aliases[CHAMPION_ALIAS], "1")

            events = read_registry_audit_history(project_root=root)
            governance_events = read_governance_snapshot(
                project_root=root
            ).events

        self.assertEqual(promoted["action"], "promotion")
        self.assertIsNone(promoted["previous_champion_version"])
        self.assertEqual(promoted_second["previous_champion_version"], "1")
        self.assertEqual(rolled_back["action"], "rollback")
        self.assertEqual(rolled_back["previous_champion_version"], "2")
        self.assertEqual([event["action"] for event in events], [
            "promotion",
            "promotion",
            "rollback",
        ])
        self.assertEqual([event["version"] for event in events], ["1", "2", "1"])
        self.assertEqual(
            [event["prior_champion_version"] for event in events],
            [None, "1", "2"],
        )
        self.assertEqual(
            [event["actor"] for event in events],
            ["reviewer", "reviewer", "reviewer"],
        )
        self.assertTrue(all(event["event_hash"] for event in events))
        mirrored = [
            event for event in governance_events
            if event["action"] in {"promotion", "rollback"}
        ]
        self.assertEqual(
            [event["action"] for event in mirrored],
            ["promotion", "promotion", "rollback"],
        )
        self.assertEqual(
            [event["source_registry_sequence"] for event in mirrored],
            [1, 2, 3],
        )
        self.assertEqual(
            len({event["event_id"] for event in mirrored}),
            3,
        )

    def test_audit_hash_chain_detects_modified_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = RegistryFixture(root)
            with patch(
                "src.hydraulic.model_registry._client",
                return_value=fixture.client,
            ):
                promote_model_version(
                    "1",
                    confirmation="PROMOTE 1",
                    project_root=root,
                    actor="reviewer",
                )
            audit_db = root / "reports" / "hydraulic" / "model_registry_audit.sqlite3"
            connection = sqlite3.connect(audit_db)
            try:
                connection.execute(
                    "UPDATE registry_actions SET actor = 'tampered' WHERE sequence = 1"
                )
                connection.commit()
            finally:
                connection.close()
            with self.assertRaisesRegex(ModelRegistryError, "hash-chain"):
                read_registry_audit_history(project_root=root)


if __name__ == "__main__":
    unittest.main()
