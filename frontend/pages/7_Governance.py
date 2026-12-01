"""Local model approval, deployment-authorization, and audit workflow."""

import pandas as pd
import streamlit as st

from frontend.ui import page_heading
from src.hydraulic.governance import (
    GovernanceError,
    authorize_model_deployment,
    current_governance_actor,
    read_governance_snapshot,
    request_model_approval,
    review_model_approval,
)
from src.hydraulic.model_registry import (
    PROJECT_ROOT,
    REGISTERED_MODEL_NAME,
    ModelRegistryError,
    read_model_registry,
    read_registry_audit_history,
)


def _approval_statuses(requests):
    statuses = {}
    for request in requests:
        key = (request.model_name, request.version)
        if key not in statuses:
            statuses[key] = request
    return statuses


def _audit_rows(governance_events, registry_events):
    source_sequences = {
        event["source_registry_sequence"]
        for event in governance_events
        if event["source_registry_sequence"] is not None
    }
    rows = [
        {
            "Event ID": event["event_id"],
            "Timestamp (UTC)": event["timestamp_utc"],
            "Actor": event["actor"],
            "Action": event["action"],
            "Model": event["model_name"],
            "Version": event["version"],
            "Reason": event["reason"],
            "Comments": event["comments"],
            "Approval request": event["approval_request_id"],
            "Authorization": event["authorization_id"],
            "Previous hash": event["previous_hash"],
            "Event hash": event["event_hash"],
            "Source": "Governance event chain",
        }
        for event in governance_events
    ]
    for event in registry_events:
        if event["sequence"] in source_sequences:
            continue
        rows.append(
            {
                "Event ID": (
                    f"legacy-registry-{event['sequence']}-"
                    f"{event['event_hash']}"
                ),
                "Timestamp (UTC)": event["timestamp_utc"],
                "Actor": event["actor"],
                "Action": event["action"],
                "Model": event["model_name"],
                "Version": event["version"],
                "Reason": "Existing MLflow champion-alias audit record.",
                "Comments": (
                    f"Previous champion: "
                    f"{event['prior_champion_version'] or 'None'}; "
                    f"new champion: {event['champion_version']}; "
                    f"run ID: {event['run_id']}."
                ),
                "Approval request": None,
                "Authorization": None,
                "Previous hash": event["previous_event_hash"],
                "Event hash": event["event_hash"],
                "Source": "Existing registry audit chain",
            }
        )
    return sorted(rows, key=lambda row: row["Timestamp (UTC)"], reverse=True)


page_heading(
    "Governance",
    "Local model approval and application-level deployment authorization, "
    "with append-only event history. This workflow does not deploy models.",
)

st.warning(
    "Local single-user demonstration only: the actor is the operating-system "
    "account running Streamlit, not an authenticated user. There is no role "
    "or access-control system. A requester cannot review their own request; "
    "use an independently authenticated reviewer before any real deployment."
)

try:
    current_actor = current_governance_actor()
except GovernanceError as exc:
    current_actor = None
    st.error(f"Current local actor could not be determined: {exc}")
else:
    st.caption(f"Recorded local actor: `{current_actor}` (not authenticated)")

try:
    governance = read_governance_snapshot(project_root=PROJECT_ROOT)
except GovernanceError as exc:
    governance = None
    st.error(f"Governance records could not be verified: {exc}")

try:
    registry = read_model_registry(project_root=PROJECT_ROOT)
except ModelRegistryError as exc:
    registry = None
    st.warning(f"Model registry is unavailable: {exc}")

try:
    registry_events = read_registry_audit_history(project_root=PROJECT_ROOT)
except ModelRegistryError as exc:
    registry_events = None
    st.error(f"Existing promotion/rollback history could not be verified: {exc}")

if governance is not None:
    if governance.audit_verified:
        st.success(
            f"Governance event chain verified · "
            f"{len(governance.events)} event(s)."
        )

    st.subheader("Approval requests")
    requests = governance.approval_requests
    statuses = _approval_statuses(requests)
    if registry and registry.versions:
        version_rows = []
        for version in registry.versions:
            approval = statuses.get((registry.model_name, version.version))
            version_rows.append(
                {
                    "Version": version.version,
                    "Model family": version.model_family,
                    "Registry status": version.registry_status,
                    "Artifact available": version.artifact_available,
                    "Approval status": (
                        approval.status.title() if approval else "Not requested"
                    ),
                    "Requester": approval.requester if approval else "",
                    "Reviewer": approval.reviewer if approval else "",
                    "Request ID": approval.request_id if approval else "",
                }
            )
        st.dataframe(
            pd.DataFrame(version_rows),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Registered versions are unavailable; version approvals cannot be requested.")

    if requests:
        request_rows = [
            {
                "Request ID": request.request_id,
                "Model": request.model_name,
                "Version": request.version,
                "Status": request.status.title(),
                "Requester": request.requester,
                "Requested (UTC)": request.requested_at_utc,
                "Reason": request.reason,
                "Reviewer": request.reviewer or "",
                "Reviewed (UTC)": request.reviewed_at_utc or "",
                "Comments": request.comments or "",
            }
            for request in requests
        ]
        st.dataframe(
            pd.DataFrame(request_rows),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No approval requests have been recorded.")

    st.markdown("#### Submit a model version for approval")
    if current_actor and registry and registry.versions:
        version_options = [version.version for version in registry.versions]
        with st.form("governance_request_approval"):
            selected_version = st.selectbox("Registered model version", version_options)
            request_reason = st.text_area(
                "Reason for approval request",
                max_chars=1000,
                help="Enter a technical rationale. Do not include personal or sensitive laboratory data.",
            )
            request_submitted = st.form_submit_button("Request approval")
        if request_submitted:
            try:
                approval_request = request_model_approval(
                    REGISTERED_MODEL_NAME,
                    selected_version,
                    request_reason,
                    actor=current_actor,
                    project_root=PROJECT_ROOT,
                )
            except GovernanceError as exc:
                st.error(f"Approval request was not recorded: {exc}")
            else:
                st.success(
                    f"Approval request {approval_request.request_id} is pending. "
                    "No deployment was performed."
                )
                st.rerun()

    st.markdown("#### Review pending requests")
    pending_requests = [request for request in requests if request.status == "pending"]
    if not pending_requests:
        st.info("There are no pending requests to review.")
    for request in pending_requests:
        with st.expander(
            f"Version {request.version} · request {request.request_id}"
        ):
            st.write(f"Requester: **{request.requester}**")
            st.write(f"Reason: {request.reason}")
            if (
                current_actor is None
                or request.requester.casefold() == current_actor.casefold()
            ):
                st.info(
                    "Self-review is blocked. A separately authenticated reviewer "
                    "is required; this local single-user app cannot establish one."
                )
            else:
                with st.form(f"review_approval_{request.request_id}"):
                    review_comments = st.text_area(
                        "Reviewer comments",
                        max_chars=2000,
                        key=f"review_comments_{request.request_id}",
                    )
                    approve = st.form_submit_button("Approve request")
                    reject = st.form_submit_button("Reject request")
                if approve or reject:
                    decision = "approved" if approve else "rejected"
                    try:
                        result = review_model_approval(
                            request.request_id,
                            decision,
                            review_comments,
                            actor=current_actor,
                            project_root=PROJECT_ROOT,
                        )
                    except GovernanceError as exc:
                        st.error(f"Request review was not recorded: {exc}")
                    else:
                        st.success(
                            f"Request {result.request_id} is {result.status}."
                        )
                        st.rerun()

    st.divider()
    st.subheader("Application-level deployment authorization")
    st.caption(
        "A grant records permission in this local governance ledger only. "
        "It is not a deployment, deployment token, FastAPI configuration change, "
        "or evidence that any service is running the selected version."
    )
    if current_actor and registry and registry.versions:
        version_options = [version.version for version in registry.versions]
        with st.form("governance_deployment_authorization"):
            authorization_version = st.selectbox(
                "Version to authorize",
                version_options,
            )
            authorization_reason = st.text_area(
                "Authorization reason",
                max_chars=1000,
                help="This decision is logged. Do not include personal or sensitive data.",
            )
            authorization_submitted = st.form_submit_button(
                "Evaluate deployment authorization"
            )
        if authorization_submitted:
            try:
                decision = authorize_model_deployment(
                    REGISTERED_MODEL_NAME,
                    authorization_version,
                    authorization_reason,
                    actor=current_actor,
                    project_root=PROJECT_ROOT,
                )
            except GovernanceError as exc:
                st.error(f"Authorization decision could not be recorded: {exc}")
            else:
                if decision.authorized:
                    st.success(
                        f"Application-level authorization granted for version "
                        f"{decision.version}. No deployment was performed."
                    )
                else:
                    st.warning(
                        f"Application-level authorization denied: "
                        f"{decision.comments}"
                    )
                st.rerun()

    deployment_events = [
        event
        for event in governance.events
        if event["action"].startswith("deployment_authorization_")
    ]
    st.markdown("#### Deployment authorization history")
    if deployment_events:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Authorization ID": event["authorization_id"],
                        "Timestamp (UTC)": event["timestamp_utc"],
                        "Decision": (
                            "Granted"
                            if event["action"] == "deployment_authorization_granted"
                            else "Denied"
                        ),
                        "Actor": event["actor"],
                        "Version": event["version"],
                        "Reason": event["reason"],
                        "Details": event["comments"],
                        "Approval request": event["approval_request_id"],
                        "Event ID": event["event_id"],
                        "Event hash": event["event_hash"],
                    }
                    for event in reversed(deployment_events)
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No deployment authorization decisions have been recorded.")

st.divider()
st.subheader("Audit event history")
if governance is not None and registry_events is not None:
    if governance.events or registry_events:
        audit_rows = _audit_rows(governance.events, registry_events)
        st.dataframe(
            pd.DataFrame(audit_rows),
            width="stretch",
            hide_index=True,
        )
        st.success(
            "The new governance event chain and existing registry audit chain "
            "both passed verification."
        )
    else:
        st.info("No governance or promotion/rollback events are recorded.")
elif governance is not None:
    st.warning(
        "Governance records verified, but existing registry promotion history "
        "could not be included."
    )

st.divider()
st.subheader("Data privacy and responsible use")
st.markdown(
    """
    - **Sensitive data:** Approval reasons and comments are persisted locally.
      Keep them technical and avoid credentials, personal identifiers, patient
      details, or raw laboratory measurements.
    - **Data minimization:** Laboratory reports should contain only information
      needed for the scientific purpose; avoid unnecessary names and contact
      details. This workflow is independent of report data and does not read it.
    - **Model provenance and limits:** Review the model card and UCI dataset
      documentation. The hydraulic model is based on one-rig benchmark data and
      is not evidence of performance on an unrepresented rig or population.
    - **Human review:** Treat predictions as decision support. Have a qualified
      person review source measurements, context, and model limitations before
      important operational or scientific decisions.
    - **Retention and access:** Events and requests are stored in the workspace
      SQLite database. This implementation provides no authenticated roles,
      retention schedule, centralized backup, or tamper-proof storage.

    These controls are a local demonstration, not legal compliance or
    enterprise-grade security.
    """
)
