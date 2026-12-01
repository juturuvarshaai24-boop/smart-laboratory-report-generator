"""Hydraulic model registry, evaluation comparison, and guarded promotion UI."""

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import APIClient, APIClientError
from frontend.ui import page_heading
from src.hydraulic.model_registry import (
    CHAMPION_ALIAS,
    SUPPORTED_TEST_EVALUATIONS,
    ModelRegistryError,
    api_default_registry_version,
    compare_registry_versions,
    configured_api_artifact,
    promote_model_version,
    read_model_registry,
    read_registry_audit_history,
    rollback_model_version,
    validate_version_for_promotion,
)

page_heading(
    "Hydraulic model registry",
    "Registry metadata and saved evaluations are distinct from the artifact "
    "currently configured for FastAPI serving.",
)

try:
    snapshot = read_model_registry()
except ModelRegistryError as exc:
    st.error(str(exc))
    st.stop()

api_artifact = configured_api_artifact()
api_version = api_default_registry_version(snapshot, api_artifact)
try:
    api_info = APIClient().model_info()
except APIClientError as exc:
    api_info = None
    st.warning(f"Configured FastAPI endpoint could not be queried: {exc}")

st.subheader("FastAPI model configuration")
api_columns = st.columns(3)
api_columns[0].metric(
    "API-reported model",
    api_info.get("model", "Unavailable") if api_info else "Unavailable",
)
api_columns[1].metric(
    "Configured default registry match",
    f"Version {api_version}" if api_version else "Unmatched",
)
api_columns[2].metric(
    "Configured API threshold",
    (
        f"{api_info['decision_threshold']:.6g}"
        if api_info and isinstance(api_info.get("decision_threshold"), (int, float))
        else "Not reported"
    ),
)
st.caption(f"Repository FastAPI default artifact: `{api_artifact['path']}`")
st.caption(
    f"Default artifact SHA-256: "
    f"`{api_artifact['artifact_sha256'] or 'file unavailable'}`"
)
st.warning(
    "The repository's FastAPI default path and artifact digest are shown "
    "separately from registry aliases. The current `/model-info` response does "
    "not expose the serving process's artifact path, digest, or registry version; "
    "therefore a remote deployed version cannot be confirmed by this dashboard. "
    "FastAPI also supports a `HYDRAULIC_MODEL_PATH` override that is private to "
    "the API process and is not inferred from the Streamlit environment. "
    "Promotion changes only the MLflow `champion` alias and does not change "
    "FastAPI's configured model or decision threshold."
)

st.divider()
st.subheader("Registered versions")
st.caption(
    f"MLflow model: `{snapshot.model_name}` · Tracking URI: `{snapshot.tracking_uri}`"
)
if not snapshot.versions:
    st.info("No hydraulic model versions were returned by the configured registry.")
else:
    version_rows = [
        {
            "Version": version.version,
            "Model family": version.model_family,
            "Run ID": version.run_id,
            "Created (UTC)": version.creation_timestamp,
            "Registry status": version.registry_status,
            "Lifecycle status": version.lifecycle_status,
            "Artifact available": version.artifact_available,
            "Artifact details": version.artifact_status,
            "Comparison ID": version.comparison_id,
            "Artifact SHA-256": version.artifact_sha256,
        }
        for version in snapshot.versions
    ]
    st.dataframe(pd.DataFrame(version_rows), width="stretch", hide_index=True)
    st.caption(
        f"Latest registered version: "
        f"{snapshot.latest_registered_version or 'None'} · "
        f"Current MLflow `{CHAMPION_ALIAS}` alias: "
        f"{snapshot.champion_version or 'Not assigned'}"
    )
    if api_version:
        st.caption(
            f"The configured default FastAPI artifact hash matches registry "
            f"version {api_version}. This identifies the repository default, "
            "not a verified remote process."
        )

    version_numbers = [version.version for version in snapshot.versions]
    st.markdown("#### Compare saved held-out test evaluations")
    selected_versions = st.multiselect(
        "Versions to compare",
        options=version_numbers,
        default=version_numbers[:2] if len(version_numbers) > 1 else version_numbers,
        format_func=lambda value: f"Version {value}",
        key="hydraulic_registry_compare_versions",
    )
    threshold_name = st.selectbox(
        "Evaluation threshold",
        options=sorted(SUPPORTED_TEST_EVALUATIONS),
        format_func=lambda value: (
            "Fixed threshold 0.50"
            if value == "threshold_0_5"
            else "Validation-selected threshold"
        ),
        key="hydraulic_registry_compare_threshold",
    )
    if st.button(
        "Compare selected versions",
        key="hydraulic_registry_compare",
    ):
        try:
            comparison = compare_registry_versions(
                selected_versions,
                threshold_name=threshold_name,
            )
        except (ModelRegistryError, ValueError) as exc:
            st.error(f"Versions cannot be compared: {exc}")
            st.session_state.pop("hydraulic_registry_comparison", None)
            st.session_state.pop("hydraulic_registry_comparison_versions", None)
        else:
            st.session_state["hydraulic_registry_comparison"] = comparison
            st.session_state["hydraulic_registry_comparison_versions"] = tuple(
                selected_versions
            )
            st.session_state["hydraulic_registry_comparison_threshold"] = (
                threshold_name
            )

    comparison = st.session_state.get("hydraulic_registry_comparison")
    if (
        st.session_state.get("hydraulic_registry_comparison_versions")
        != tuple(selected_versions)
        or st.session_state.get("hydraulic_registry_comparison_threshold")
        != threshold_name
    ):
        comparison = None
    if comparison is not None:
        st.caption(
            f"Same held-out UCI test partition: cycles "
            f"{comparison.test_cycle_range[0]}–{comparison.test_cycle_range[1]}, "
            f"{comparison.test_sample_count:,} samples "
            f"({comparison.test_class_counts[0]:,} negative / "
            f"{comparison.test_class_counts[1]:,} positive). "
            f"Evaluation: {comparison.threshold_name}."
        )
        comparison_rows = []
        chart_rows = []
        for evaluation in comparison.evaluations:
            for metric, value in evaluation.metrics.items():
                comparison_rows.append(
                    {
                        "Version": evaluation.version,
                        "Model family": evaluation.model_family,
                        "Run ID": evaluation.run_id,
                        "Comparison ID": evaluation.comparison_id,
                        "Metric": metric.replace("_", " ").title(),
                        "Value": value,
                    }
                )
                if value is not None:
                    chart_rows.append(
                        {
                            "Version": f"v{evaluation.version} · "
                            f"{evaluation.model_family}",
                            "Metric": metric.replace("_", " ").title(),
                            "Value": value,
                        }
                    )
        st.dataframe(
            pd.DataFrame(comparison_rows),
            width="stretch",
            hide_index=True,
        )
        if chart_rows:
            figure = px.bar(
                pd.DataFrame(chart_rows),
                x="Metric",
                y="Value",
                color="Version",
                barmode="group",
                range_y=[0, 1],
                template="plotly_dark",
                title="Saved metrics on the same held-out test partition",
            )
            figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title_text="",
                yaxis_title="Score",
            )
            st.plotly_chart(figure, width="stretch")
        confusion_rows = []
        for evaluation in comparison.evaluations:
            tn, fp = evaluation.confusion_matrix[0]
            fn, tp = evaluation.confusion_matrix[1]
            confusion_rows.append(
                {
                    "Version": evaluation.version,
                    "Decision threshold": evaluation.threshold,
                    "True negative": tn,
                    "False positive": fp,
                    "False negative": fn,
                    "True positive": tp,
                }
            )
        st.dataframe(
            pd.DataFrame(confusion_rows),
            width="stretch",
            hide_index=True,
        )
        st.info(
            "These are existing saved evaluation results, not fresh test-set "
            "tuning. Versions are compared only when their source archive, "
            "held-out test cycles, class counts, and threshold match."
        )
    elif len(selected_versions) > 1:
        st.info("Run the comparison to display results for the current selection.")

    st.divider()
    st.subheader("Controlled promotion and rollback")
    st.caption(
        "Promotion/rollback assigns the MLflow `champion` alias only. It does "
        "not update the FastAPI model path, restart a service, or change the "
        "decision threshold."
    )
    action_version = st.selectbox(
        "Target version",
        options=version_numbers,
        format_func=lambda value: f"Version {value}",
        key="hydraulic_registry_action_version",
    )
    if st.button(
        "Validate artifact and API compatibility",
        key="hydraulic_registry_validate",
    ):
        try:
            validation = validate_version_for_promotion(action_version)
        except ModelRegistryError as exc:
            st.session_state.pop("hydraulic_registry_validation", None)
            st.error(f"Version validation failed: {exc}")
        else:
            st.session_state["hydraulic_registry_validation"] = validation
    validation = st.session_state.get("hydraulic_registry_validation")
    if validation and validation.version == action_version:
        st.success(
            f"Version {validation.version} passed compatibility validation "
            f"(SHA-256 `{validation.artifact_sha256}`)."
        )
        for check in validation.checks:
            st.write(f"- {check}")

    promote_confirmation = st.text_input(
        f"Type PROMOTE {action_version} to promote",
        key="hydraulic_registry_promote_confirmation",
    )
    if st.button(
        "Promote selected version",
        type="primary",
        key="hydraulic_registry_promote",
    ):
        try:
            result = promote_model_version(
                action_version,
                confirmation=promote_confirmation,
            )
        except ModelRegistryError as exc:
            st.error(f"Promotion was not completed: {exc}")
        else:
            st.success(
                f"Version {result['version']} is now the MLflow champion alias. "
                "FastAPI continues to use its separately configured artifact."
            )
            st.rerun()

    rollback_confirmation = st.text_input(
        f"Type ROLLBACK {action_version} to move champion alias",
        key="hydraulic_registry_rollback_confirmation",
    )
    if st.button(
        "Rollback champion alias to selected version",
        key="hydraulic_registry_rollback",
    ):
        try:
            result = rollback_model_version(
                action_version,
                confirmation=rollback_confirmation,
            )
        except ModelRegistryError as exc:
            st.error(f"Rollback was not completed: {exc}")
        else:
            st.success(
                f"MLflow champion alias moved to version {result['version']}. "
                "FastAPI continues to use its separately configured artifact."
            )
            st.rerun()

    st.divider()
    st.subheader("Promotion and rollback audit history")
    st.caption(
        "Events are stored in a local SQLite file with a SHA-256 hash chain. "
        "The actor is the operating-system account running Streamlit; this app "
        "does not authenticate users or provide tamper-proof external audit "
        "retention. The chain detects edits/reordering but cannot detect removal "
        "of its final events without an external anchor. Use shared durable "
        "storage and identity controls before multi-instance or production "
        "governance use."
    )
    try:
        audit_events = read_registry_audit_history()
    except ModelRegistryError as exc:
        st.error(f"Audit history could not be verified: {exc}")
    else:
        if audit_events:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Sequence": event["sequence"],
                            "Timestamp (UTC)": event["timestamp_utc"],
                            "Actor": event["actor"],
                            "Action": event["action"],
                            "Version": event["version"],
                            "Previous champion": (
                                event["prior_champion_version"] or "None"
                            ),
                            "New champion": event["champion_version"],
                            "Run ID": event["run_id"],
                            "Artifact SHA-256": event["artifact_sha256"],
                            "Event hash": event["event_hash"],
                        }
                        for event in audit_events
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No promotion or rollback actions have been recorded.")
