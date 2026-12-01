"""Read-only view of actual MLflow experiment runs and logged artifacts."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.tracking_client import (
    TrackingUnavailableError,
    read_tracking_overview,
)
from frontend.ui import page_heading


def _format_timestamp(milliseconds: int | None) -> str:
    if milliseconds is None:
        return "Not recorded"
    return datetime.fromtimestamp(milliseconds / 1000, tz=UTC).isoformat()


page_heading(
    "Experiments",
    "Stored hydraulic experiment runs, parameters, metrics, and artifact paths "
    "read from MLflow.",
)

try:
    snapshot = read_tracking_overview()
except TrackingUnavailableError as exc:
    st.error(str(exc))
else:
    experiment = snapshot["experiment"]
    runs = snapshot["runs"]
    st.caption(f"MLflow tracking URI: `{snapshot['tracking_uri']}`")
    if not experiment:
        st.info("The hydraulic experiment is not present in this tracking store.")
    elif not runs:
        st.info(
            f"Experiment `{experiment['name']}` exists but has no runs in "
            "this tracking store."
        )
        st.caption(
            "Creating the experiment does not import historical runs or "
            "create metrics, artifacts, or model versions. Genuine runs are "
            "recorded only when the existing comparison pipeline logs a "
            "validated saved comparison to this tracking URI."
        )
    else:
        st.caption(
            f"Experiment `{experiment['name']}` · ID `{experiment['experiment_id']}` "
            f"· lifecycle `{experiment['lifecycle_stage']}`"
        )
        rows = []
        for run in runs:
            metrics = run["metrics"]
            rows.append(
                {
                    "Run ID": run["run_id"],
                    "Run": run["run_name"],
                    "Candidate": run["candidate"],
                    "Status": run["status"],
                    "Started (UTC)": _format_timestamp(run["start_time"]),
                    "Completed (UTC)": _format_timestamp(run["end_time"]),
                    "Comparison ID": run["comparison_id"],
                    "Test accuracy (0.5)": metrics.get(
                        "test.threshold_0_5.accuracy"
                    ),
                    "Test F1 (0.5)": metrics.get("test.threshold_0_5.f1"),
                    "Test balanced accuracy (0.5)": metrics.get(
                        "test.threshold_0_5.balanced_accuracy"
                    ),
                    "Validation ROC-AUC (0.5)": metrics.get(
                        "validation.threshold_0_5.roc_auc"
                    ),
                    "Parameters": len(run["parameters"]),
                    "Artifacts": len(run["artifacts"]),
                }
            )
        dataframe = pd.DataFrame(rows)
        st.dataframe(dataframe, width="stretch", hide_index=True)

        chart_data = dataframe.melt(
            id_vars=["Candidate"],
            value_vars=[
                "Test accuracy (0.5)",
                "Test F1 (0.5)",
                "Test balanced accuracy (0.5)",
            ],
            var_name="Metric",
            value_name="Value",
        ).dropna(subset=["Value"])
        if not chart_data.empty:
            chart = px.bar(
                chart_data,
                x="Candidate",
                y="Value",
                color="Metric",
                barmode="group",
                template="plotly_dark",
                color_discrete_sequence=["#4f9cff", "#55c7b1", "#bb86fc"],
                title="Logged held-out benchmark metrics",
            )
            chart.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title_text="",
                yaxis_range=[0, 1],
            )
            st.plotly_chart(chart, width="stretch")
        else:
            st.info("No comparable held-out metric values are logged for charting.")

        for run in runs:
            with st.expander(
                f"{run['run_name'] or 'Unnamed run'} · {run['run_id']}"
            ):
                st.caption(
                    f"Run status: {run['status']} · started "
                    f"{_format_timestamp(run['start_time'])} · completed "
                    f"{_format_timestamp(run['end_time'])}"
                )
                st.markdown("**Logged metrics**")
                st.json(run["metrics"])
                st.markdown("**Parameters**")
                st.json(run["parameters"])
                st.markdown("**Artifact paths**")
                if run["artifacts"]:
                    st.code("\n".join(run["artifacts"]))
                else:
                    st.info("This run has no listed artifact files.")
        st.caption(
            "These are logged historical evaluation metrics, not live production "
            "performance measurements. Artifact paths are metadata; contents are "
            "not downloaded by this page."
        )
