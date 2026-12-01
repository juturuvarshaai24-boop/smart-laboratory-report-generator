"""Integrated MLOps overview using live API and stored project results."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import APIClient, APIClientError
from frontend.config import settings
from frontend.tracking_client import (
    TrackingUnavailableError,
    read_tracking_overview,
)
from frontend.ui import page_heading
from src.hydraulic.concept_drift import ConceptDriftEvaluation
from src.hydraulic.drift import DriftAnalysis
from src.hydraulic.governance import GovernanceError, read_governance_snapshot
from src.hydraulic.model_registry import (
    ModelRegistryError,
    RegistrySnapshot,
    api_default_registry_version,
    configured_api_artifact,
    read_model_registry,
    read_registry_audit_history,
)
from src.hydraulic.performance import PerformanceEvaluation


def _format_timestamp(milliseconds: int | None) -> str:
    if milliseconds is None:
        return "Not recorded"
    return datetime.fromtimestamp(milliseconds / 1000, tz=UTC).isoformat()


def _recorded_pipeline_status(runs: list[dict[str, Any]]) -> str:
    return str(runs[0].get("status", "Unknown")) if runs else "No recorded runs"


def _render_experiment_summary(tracking: dict[str, Any] | None) -> None:
    st.subheader("Experiment and pipeline activity")
    if not tracking:
        st.info("Stored MLflow metadata is unavailable.")
        return
    experiment = tracking.get("experiment")
    runs = tracking.get("runs", [])
    if not experiment:
        st.info("The hydraulic MLflow experiment is not present in this store.")
        return

    st.caption(
        f"MLflow experiment: `{experiment['name']}` · "
        f"ID `{experiment['experiment_id']}` · "
        f"lifecycle `{experiment['lifecycle_stage']}`"
    )
    if not runs:
        st.info("The experiment has no recorded runs.")
        return

    latest = runs[0]
    latest_columns = st.columns(4)
    latest_columns[0].metric(
        "Latest recorded run status",
        str(latest.get("status", "Unknown")),
        help="MLflow run status, not a workflow-orchestrator pipeline status.",
    )
    latest_columns[1].metric(
        "Candidate",
        str(latest.get("candidate", "Unknown")),
    )
    latest_columns[2].metric(
        "Started (UTC)",
        _format_timestamp(latest.get("start_time")),
    )
    latest_columns[3].metric(
        "Completed (UTC)",
        _format_timestamp(latest.get("end_time")),
    )
    st.caption(
        f"Run `{latest['run_id']}` · `{latest.get('run_name') or 'Unnamed run'}` · "
        f"comparison `{latest.get('comparison_id') or 'Not tagged'}`"
    )

    chart_rows = []
    for run in runs[:20]:
        for key, label in (
            ("test.threshold_0_5.accuracy", "Test accuracy · threshold 0.50"),
            ("test.threshold_0_5.f1", "Test F1 · threshold 0.50"),
        ):
            value = run.get("metrics", {}).get(key)
            if value is not None:
                chart_rows.append(
                    {
                        "Run": str(run.get("run_name") or run["run_id"])[:28],
                        "Candidate": run.get("candidate", "unknown"),
                        "Metric": label,
                        "Value": value,
                    }
                )
    if chart_rows:
        chart = px.bar(
            pd.DataFrame(chart_rows),
            x="Candidate",
            y="Value",
            color="Metric",
            barmode="group",
            hover_data=["Run"],
            range_y=[0, 1],
            template="plotly_dark",
            title="Stored chronological test metrics",
        )
        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            yaxis_title="Saved metric",
            margin={"l": 8, "r": 8, "t": 34, "b": 8},
        )
        st.plotly_chart(chart, width="stretch")
        st.caption(
            "Historical MLflow evaluation results. These are retrospective "
            "benchmark metrics, not live production performance."
        )
    else:
        st.info("No stored test accuracy/F1 metrics were found for charting.")

    run_rows = [
        {
            "Run ID": run["run_id"],
            "Run": run.get("run_name") or "Unnamed run",
            "Candidate": run.get("candidate", "unknown"),
            "Status": run.get("status", "Unknown"),
            "Started (UTC)": _format_timestamp(run.get("start_time")),
            "Completed (UTC)": _format_timestamp(run.get("end_time")),
            "Comparison ID": run.get("comparison_id", ""),
            "Logged metrics": len(run.get("metrics", {})),
            "Parameters": len(run.get("parameters", {})),
            "Artifacts": len(run.get("artifacts", [])),
        }
        for run in runs[:10]
    ]
    st.dataframe(pd.DataFrame(run_rows), width="stretch", hide_index=True)
    with st.expander("Latest run: logged metrics, parameters, and artifacts"):
        st.json(
            {
                "run_id": latest["run_id"],
                "status": latest.get("status"),
                "start_time_utc": _format_timestamp(latest.get("start_time")),
                "end_time_utc": _format_timestamp(latest.get("end_time")),
                "metrics": latest.get("metrics", {}),
                "parameters": latest.get("parameters", {}),
                "artifact_paths": latest.get("artifacts", []),
            }
        )


def _render_model_registry(registry: RegistrySnapshot | None, error: str | None) -> None:
    st.subheader("Model registry")
    if error:
        st.warning(error)
        return
    if not registry or not registry.versions:
        st.info("No registered hydraulic model versions are available.")
        return
    latest = next(
        (
            version
            for version in registry.versions
            if version.version == registry.latest_registered_version
        ),
        None,
    )
    columns = st.columns(4)
    columns[0].metric(
        "Registered model",
        registry.model_name,
    )
    columns[1].metric(
        "Latest registered",
        f"v{latest.version}" if latest else "Unavailable",
    )
    columns[2].metric(
        "Champion alias",
        f"v{registry.champion_version}" if registry.champion_version else "Not set",
        help="An MLflow alias; it does not deploy or select the FastAPI model.",
    )
    columns[3].metric(
        "Latest artifact",
        "Available" if latest and latest.artifact_available else "Unavailable",
    )
    if latest:
        st.caption(
            f"Latest version: {latest.model_family} · registry status "
            f"{latest.registry_status} · run `{latest.run_id}` · "
            f"artifact {latest.artifact_status}"
        )


def _render_monitoring_summaries() -> None:
    st.subheader("Monitoring summaries")
    performance = st.session_state.get("hydraulic_performance_evaluation")
    drift = st.session_state.get("hydraulic_drift_analysis")
    concept = st.session_state.get("hydraulic_concept_drift_evaluation")
    columns = st.columns(3)

    if isinstance(performance, PerformanceEvaluation):
        metrics = performance.current
        columns[0].metric(
            "Retrospective test accuracy",
            f"{metrics.accuracy:.3f}",
            help="Saved model on the fixed, labelled UCI test partition.",
        )
        columns[0].caption(
            f"Retrospective chronological benchmark data · "
            f"{metrics.sample_count:,} labelled test cycles."
        )
        columns[0].caption(
            f"F1 {metrics.f1:.3f} · ROC-AUC "
            f"{metrics.roc_auc:.3f}" if metrics.roc_auc is not None else
            f"F1 {metrics.f1:.3f} · ROC-AUC unavailable."
        )
        columns[0].caption(
            f"Baseline accuracy {performance.baseline.accuracy:.3f} at threshold "
            f"{performance.baseline.threshold:.2f}; current threshold "
            f"{metrics.threshold:.6g}."
        )
    else:
        columns[0].metric("Model performance", "Not evaluated this session")
        columns[0].caption(
            "Run the existing retrospective performance evaluation on the "
            "ML Monitoring page."
        )

    if isinstance(drift, DriftAnalysis):
        columns[1].metric(
            "Input drift · offline result",
            drift.status,
            f"{drift.flagged_feature_count} flagged features",
        )
        columns[1].caption(
            f"{drift.comparison_data_category} · "
            f"{drift.reference_sample_count:,} reference / "
            f"{drift.comparison_sample_count:,} comparison rows."
        )
        columns[1].caption(
            f"Reference `{drift.reference_dataset_id}` · "
            f"comparison `{drift.comparison_dataset_id}`."
        )
    else:
        columns[1].metric("Input drift", "Not evaluated this session")
        columns[1].caption(
            "The offline input-drift analysis is available on the ML Monitoring page."
        )

    if isinstance(concept, ConceptDriftEvaluation):
        retrospective = concept.retrospective
        synthetic = concept.synthetic
        columns[2].metric(
            "Retrospective concept drift",
            retrospective.status,
            f"{concept.test_sample_count:,} labelled test cycles",
        )
        columns[2].caption(
            f"{retrospective.dataset_category}; no production labels or "
            "telemetry are connected."
        )
        columns[2].caption(
            f"Synthetic controlled concept drift: "
            f"{synthetic.affected_sample_count:,} "
            f"synthetic label changes; not production evidence."
        )
    else:
        columns[2].metric("Concept drift", "Not evaluated this session")
        columns[2].caption(
            "Retrospective and synthetic analyses are available on ML Monitoring."
        )


def _overview_audit_rows(governance_events, registry_events):
    source_sequences = {
        event["source_registry_sequence"]
        for event in governance_events
        if event["source_registry_sequence"] is not None
    }
    rows = [
        {
            "Timestamp (UTC)": event["timestamp_utc"],
            "Event ID": event["event_id"],
            "Action": event["action"],
            "Actor": event["actor"],
            "Model": event["model_name"],
            "Version": event["version"],
            "Reason": event["reason"],
        }
        for event in governance_events
    ]
    for event in registry_events:
        if event["sequence"] in source_sequences:
            continue
        rows.append(
            {
                "Timestamp (UTC)": event["timestamp_utc"],
                "Event ID": f"legacy-registry-{event['sequence']}-{event['event_hash']}",
                "Action": event["action"],
                "Actor": event["actor"],
                "Model": event["model_name"],
                "Version": event["version"],
                "Reason": "Existing MLflow champion-alias audit record.",
            }
        )
    return sorted(rows, key=lambda row: row["Timestamp (UTC)"], reverse=True)


page_heading(
    "Smart Laboratory Intelligence Platform",
    "Integrated system status for laboratory reporting and hydraulic MLOps. "
    "Live health, stored experiment metadata, and retrospective analyses are "
    "labelled separately.",
)

api_client = APIClient()
api_health = None
api_health_error = None
health_started = time.perf_counter()
try:
    api_health = api_client.health()
except APIClientError as exc:
    api_health_error = str(exc)
api_health_latency_ms = (time.perf_counter() - health_started) * 1000

model_info = None
model_info_error = None
model_info_started = time.perf_counter()
try:
    model_info = api_client.model_info()
except APIClientError as exc:
    model_info_error = str(exc)
model_info_latency_ms = (time.perf_counter() - model_info_started) * 1000

tracking = None
tracking_error = None
try:
    tracking = read_tracking_overview()
except TrackingUnavailableError as exc:
    tracking_error = str(exc)

registry = None
registry_error = None
try:
    registry = read_model_registry()
except ModelRegistryError as exc:
    registry_error = str(exc)

try:
    api_artifact = configured_api_artifact()
except OSError as exc:
    api_artifact = {
        "comparison_id": None,
        "model_family": None,
        "path": None,
        "artifact_sha256": None,
        "version": None,
        "status": f"Configured artifact metadata unavailable: {exc}",
    }

audit_events = None
audit_error = None
try:
    audit_events = read_registry_audit_history()
except ModelRegistryError as exc:
    audit_error = str(exc)

governance_snapshot = None
governance_error = None
try:
    governance_snapshot = read_governance_snapshot()
except GovernanceError as exc:
    governance_error = str(exc)

runs = tracking.get("runs", []) if tracking else []
repository_default_version = (
    api_default_registry_version(registry, api_artifact) if registry else None
)
repository_default_label = (
    f"registry version {repository_default_version}"
    if repository_default_version
    else "no matching registry version"
)
api_identity = "Serving model identity not verified"
api_info_digest = model_info.get("artifact_sha256") if model_info else None
if api_info_digest is not None and registry:
    matching = [
        version
        for version in registry.versions
        if version.artifact_sha256 == api_info_digest
    ]
    if len(matching) == 1:
        api_identity = f"Registry version {matching[0].version}"

st.subheader("Platform status")
status_columns = st.columns(5)
status_columns[0].metric(
    "FastAPI health",
    (
        "Healthy"
        if api_health and api_health.get("status") == "healthy"
        else "Unavailable"
    ),
)
status_columns[1].metric(
    "Health request latency",
    f"{api_health_latency_ms:.1f} ms",
    help="Measured with a live HTTP request to the configured /health endpoint.",
)
status_columns[2].metric(
    "Latest recorded MLflow run",
    _recorded_pipeline_status(runs),
    help="MLflow run status; no CI/CD or workflow-orchestrator status is connected.",
)
status_columns[3].metric(
    "Champion alias",
    (
        f"v{registry.champion_version}"
        if registry and registry.champion_version
        else "Not set"
    ),
)
status_columns[4].metric(
    "Serving model identity",
    api_identity,
    help="The API does not expose a serving artifact digest or registry version.",
)

if api_health_error:
    st.warning(f"Live FastAPI health check failed: {api_health_error}")
if model_info_error:
    st.warning(f"FastAPI model information is unavailable: {model_info_error}")
if tracking_error:
    st.warning(f"MLflow metadata unavailable: {tracking_error}")
if audit_error:
    st.warning(f"Registry promotion history could not be verified: {audit_error}")
if governance_error:
    st.warning(f"Governance event history could not be verified: {governance_error}")

with st.expander("API and deployment configuration"):
    st.caption(f"Configured API target: `{settings.api_base_url}`")
    st.caption(
        f"Live model-info request latency: {model_info_latency_ms:.1f} ms."
    )
    if model_info:
        st.json(model_info)
    st.caption(
        "The configured repository default artifact is not proof of the artifact "
        "loaded by a remote API process."
    )
    st.caption(f"Repository default path: `{api_artifact.get('path')}`")
    st.caption(
        f"Repository default SHA-256: "
        f"`{api_artifact.get('artifact_sha256') or 'Unavailable'}`"
    )
    st.caption(
        f"Comparison: `{api_artifact.get('comparison_id')}` · "
        f"family: `{api_artifact.get('model_family')}`"
    )
    st.caption(
        "Repository default artifact hash match: "
        f"{repository_default_label}."
    )
    st.caption(
        "Deployment provider, deployed revision, uptime, request counts, and "
        "serving process environment are not exposed by the current API."
    )

st.divider()
_render_experiment_summary(tracking)

st.divider()
_render_model_registry(registry, registry_error)

st.divider()
_render_monitoring_summaries()

st.divider()
st.subheader("Recent governance events")
if audit_events is None or governance_snapshot is None:
    st.info("One or more governance audit histories are unavailable.")
else:
    recent_events = _overview_audit_rows(
        governance_snapshot.events,
        audit_events,
    )[:5]
    if not recent_events:
        st.info("No governance or promotion/rollback events are recorded.")
    else:
        st.dataframe(
            pd.DataFrame(recent_events),
            width="stretch",
            hide_index=True,
        )
        st.success(
            f"Governance and registry audit chains verified; showing "
            f"{len(recent_events)} most recent events."
        )
        st.caption(
            "This is local hash-chained history, not authenticated enterprise "
            "audit infrastructure. See Governance for controls and limitations."
        )

st.info(
    "Use the sidebar for detailed ML monitoring, model version management, "
    "experiments, governance, and independent laboratory report generation. "
    "The report workflow does not load or invoke the hydraulic model."
)
