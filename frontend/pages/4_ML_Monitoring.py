"""Offline hydraulic input-drift analysis using verified UCI demonstration data."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.drift_demo import DriftDemoFrames, load_drift_demo_frames
from frontend.tracking_client import (
    TrackingUnavailableError,
    read_tracking_overview,
)
from frontend.ui import page_heading
from src.hydraulic.concept_drift import (
    ConceptDriftError,
    ConceptDriftEvaluation,
    ConceptWindowMetrics,
    evaluate_hydraulic_concept_drift,
)
from src.hydraulic.data import DatasetIntegrityError
from src.hydraulic.drift import (
    FEATURE_NAMES,
    DriftAnalysis,
    DriftDataCategory,
    analyze_drift,
)
from src.hydraulic.performance import (
    PERFORMANCE_METRICS,
    BinaryPerformanceMetrics,
    PerformanceEvaluation,
    PerformanceEvaluationError,
    assess_warning_thresholds,
    evaluate_hydraulic_performance,
)

DEFAULT_WARNING_THRESHOLDS = {
    "accuracy": 0.90,
    "precision": 0.90,
    "recall": 0.90,
    "f1": 0.90,
    "roc_auc": 0.90,
}


@st.cache_data(show_spinner=False)
def _cached_drift_demo_frames() -> DriftDemoFrames:
    return load_drift_demo_frames()


@st.cache_data(show_spinner=False)
def _cached_tracking_overview() -> dict:
    return read_tracking_overview()


def _format_metric(value: float | None) -> str:
    return "Not available" if value is None else f"{value:.3f}"


def _format_interval(value: tuple[float, float] | None) -> str:
    if value is None:
        return "Not available"
    return f"{value[0]:.3f}–{value[1]:.3f}"


def _render_performance_evaluation(
    evaluation: PerformanceEvaluation,
    warning_thresholds: dict[str, float],
) -> None:
    current: BinaryPerformanceMetrics = evaluation.current
    baseline: BinaryPerformanceMetrics = evaluation.baseline
    assessment = assess_warning_thresholds(current, warning_thresholds)

    st.markdown("#### Current retrospective evaluation")
    if assessment.status == "WARNING":
        below = ", ".join(
            f"{metric} ({getattr(current, metric):.3f} < "
            f"{warning_thresholds[metric]:.3f})"
            for metric in assessment.below_threshold
        )
        st.warning(
            f"WARNING under the configured dashboard thresholds: {below}. "
            "This is not a production alert."
        )
    elif assessment.status == "INCOMPLETE":
        st.info(
            "INCOMPLETE: at least one configured metric is unavailable for "
            "this evaluation."
        )
    else:
        st.success(
            "Within configured dashboard thresholds. This is a retrospective "
            "benchmark result, not a production health status."
        )

    comparisons = {item.metric: item for item in evaluation.comparisons}
    metric_columns = st.columns(len(PERFORMANCE_METRICS))
    for column, metric in zip(metric_columns, PERFORMANCE_METRICS, strict=True):
        value = getattr(current, metric)
        comparison = comparisons[metric]
        delta = (
            None
            if comparison.percentage_point_change is None
            else f"{comparison.percentage_point_change:+.2f} pp vs 0.50"
        )
        column.metric(metric.replace("_", " ").title(), _format_metric(value), delta)

    st.caption(
        f"Model: `{evaluation.model_family}` · API threshold: "
        f"{current.threshold:.6g} · Baseline threshold: {baseline.threshold:.2f}"
    )
    st.markdown("#### Confusion matrix")
    matrix = current.confusion_matrix
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted no leakage (0)", "Predicted leakage (1)"],
            y=["Actual no leakage (0)", "Actual leakage (1)"],
            colorscale="Blues",
            showscale=False,
            text=matrix,
            texttemplate="%{text}",
            hovertemplate=(
                "Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        template="plotly_dark",
        xaxis_title="Predicted label",
        yaxis_title="Actual label",
        margin={"l": 10, "r": 10, "t": 15, "b": 10},
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        f"TN {current.true_negative} · FP {current.false_positive} · "
        f"FN {current.false_negative} · TP {current.true_positive} · "
        f"positive class: label 1 (pump leakage present)"
    )
    if current.roc_auc is None and current.roc_auc_unavailable_reason:
        st.caption(f"ROC-AUC unavailable: {current.roc_auc_unavailable_reason}")

    st.markdown("#### Baseline comparison on the same test partition")
    chart_rows = []
    for metric in PERFORMANCE_METRICS:
        baseline_value = getattr(baseline, metric)
        current_value = getattr(current, metric)
        if baseline_value is None or current_value is None:
            continue
        chart_rows.extend(
            [
                {
                    "Metric": metric.replace("_", " ").title(),
                    "Evaluation": "Documented baseline · threshold 0.50",
                    "Value": baseline_value,
                },
                {
                    "Metric": metric.replace("_", " ").title(),
                    "Evaluation": "API threshold · validation-selected",
                    "Value": current_value,
                },
            ]
        )
    if chart_rows:
        chart = px.bar(
            pd.DataFrame(chart_rows),
            x="Metric",
            y="Value",
            color="Evaluation",
            barmode="group",
            template="plotly_dark",
            color_discrete_sequence=["#4f9cff", "#55c7b1"],
            range_y=[0, 1],
        )
        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            yaxis_title="Score",
        )
        st.plotly_chart(chart, width="stretch")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Metric": item.metric.replace("_", " ").title(),
                    "Baseline": item.baseline,
                    "Current": item.current,
                    "Absolute difference": item.absolute_difference,
                    "Change (percentage points)": item.percentage_point_change,
                    "Indicator": item.indicator.title(),
                }
                for item in evaluation.comparisons
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Evaluation provenance and limitations")
    st.caption(
        f"Category: {evaluation.data_category} · Dataset: {evaluation.dataset_name} "
        f"(DOI {evaluation.dataset_doi})"
    )
    st.caption(
        f"Comparison: `{evaluation.comparison_id}` · Partition: "
        f"{evaluation.split_name} · Cycles {evaluation.cycle_id_start}–"
        f"{evaluation.cycle_id_end} · {current.sample_count:,} labelled samples · "
        f"{current.negative_count:,} negative / {current.positive_count:,} positive"
    )
    st.caption(
        f"Evaluation timestamp (UTC): "
        f"{evaluation.evaluation_timestamp.isoformat()} · "
        f"Source archive SHA-256: `{evaluation.archive_sha256}`"
    )
    st.caption(evaluation.positive_class_definition)
    st.caption(evaluation.averaging_strategy)
    st.info(
        "Baseline and current metrics use the same held-out UCI test cycles and "
        "the same saved model. The baseline uses threshold 0.50; current uses "
        "the API threshold selected on validation data. Differences therefore "
        "show threshold-policy effects, not model improvement over time. This "
        "is a retrospective evaluation—not live production monitoring. New "
        "evaluations are shown in this session only and are not persisted."
    )


def _render_mlflow_history() -> None:
    with st.expander("Historical MLflow evaluation runs"):
        st.caption(
            "This table is read from existing MLflow records. It contains "
            "historical UCI comparison runs, not production telemetry."
        )
        if st.button(
            "Load historical MLflow runs",
            key="hydraulic_performance_load_mlflow",
        ):
            st.session_state["hydraulic_performance_history_requested"] = True
        if not st.session_state.get("hydraulic_performance_history_requested"):
            return
        try:
            snapshot = _cached_tracking_overview()
        except TrackingUnavailableError as exc:
            st.error(str(exc))
            return
        rows = []
        for run in snapshot["runs"]:
            metrics = run["metrics"]
            if "test.threshold_0_5.accuracy" not in metrics:
                continue
            timestamp = run["start_time"]
            rows.append(
                {
                    "Evaluation category": "Historical UCI comparison run",
                    "Started (UTC)": (
                        pd.to_datetime(timestamp, unit="ms", utc=True).isoformat()
                        if timestamp is not None
                        else "Not recorded"
                    ),
                    "Candidate": run["candidate"],
                    "Status": run["status"],
                    "Comparison ID": run["comparison_id"],
                    "Run ID": run["run_id"],
                    "Test accuracy (0.50)": metrics.get(
                        "test.threshold_0_5.accuracy"
                    ),
                    "Test F1 (0.50)": metrics.get("test.threshold_0_5.f1"),
                    "Test ROC-AUC (0.50)": metrics.get("test.threshold_0_5.roc_auc"),
                    "Test recall (validation threshold)": metrics.get(
                        "test.validation_selected.recall"
                    ),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("No historical hydraulic evaluation runs were returned.")
        st.caption(
            "The newly calculated retrospective result above is not written to "
            "MLflow; this view does not create run history."
        )


def _concept_window_rows(
    windows: tuple[ConceptWindowMetrics, ...],
) -> list[dict[str, object]]:
    rows = []
    for window in windows:
        metrics = window.metrics
        rows.append(
            {
                "Window": window.window_name,
                "Data category": window.data_category,
                "Dataset ID": window.dataset_id,
                "Cycles": f"{window.cycle_id_start}–{window.cycle_id_end}",
                "Samples": metrics.sample_count,
                "Negative": metrics.negative_count,
                "Positive": metrics.positive_count,
                "Positive prevalence": window.positive_prevalence,
                "Prevalence 95% Wilson interval": (
                    _format_interval(window.positive_prevalence_interval)
                ),
                "Accuracy": metrics.accuracy,
                "Accuracy 95% Wilson interval": _format_interval(
                    window.accuracy_interval
                ),
                "Precision": metrics.precision,
                "Precision 95% Wilson interval": _format_interval(
                    window.precision_interval
                ),
                "Recall": metrics.recall,
                "Recall 95% Wilson interval": _format_interval(
                    window.recall_interval
                ),
                "F1": metrics.f1,
                "ROC-AUC": metrics.roc_auc,
                "Score separation (positive − negative)": (
                    window.conditional_score_separation
                ),
            }
        )
    return rows


def _render_concept_window_metrics(windows: tuple[ConceptWindowMetrics, ...]) -> None:
    if not windows:
        st.info("No chronological windows could be formed from this evaluation.")
        return
    st.dataframe(
        pd.DataFrame(_concept_window_rows(windows)),
        width="stretch",
        hide_index=True,
    )
    performance_rows = []
    prevalence_rows = []
    for window in windows:
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            value = getattr(window.metrics, metric)
            if value is not None:
                performance_rows.append(
                    {
                        "Window": window.window_name,
                        "Metric": metric.replace("_", " ").title(),
                        "Value": value,
                    }
                )
        lower, upper = window.positive_prevalence_interval
        prevalence_rows.append(
            {
                "Window": window.window_name,
                "Positive prevalence": window.positive_prevalence,
                "Lower error": window.positive_prevalence - lower,
                "Upper error": upper - window.positive_prevalence,
            }
        )
    if performance_rows:
        performance_chart = px.bar(
            pd.DataFrame(performance_rows),
            x="Metric",
            y="Value",
            color="Window",
            barmode="group",
            range_y=[0, 1],
            template="plotly_dark",
            title="Fixed-model performance by chronological window",
        )
        performance_chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            yaxis_title="Score",
        )
        st.plotly_chart(performance_chart, width="stretch")
    prevalence_chart = px.bar(
        pd.DataFrame(prevalence_rows),
        x="Window",
        y="Positive prevalence",
        error_y="Upper error",
        error_y_minus="Lower error",
        range_y=[0, 1],
        template="plotly_dark",
        title="Label prevalence by chronological window",
    )
    prevalence_chart.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title="Positive-label proportion",
    )
    st.plotly_chart(prevalence_chart, width="stretch")

    association_rows = []
    for window in windows:
        association = window.feature_label_association
        association_rows.append(
            {
                "Window": window.window_name,
                "Feature": association.feature_name,
                "Fixed cutpoint": association.cutpoint,
                "High-feature positive rate": association.high_positive_rate,
                "High rate 95% Wilson interval": _format_interval(
                    association.high_positive_rate_interval
                ),
                "High group n": association.high_count,
                "Low-feature positive rate": association.low_positive_rate,
                "Low rate 95% Wilson interval": _format_interval(
                    association.low_positive_rate_interval
                ),
                "Low group n": association.low_count,
                "High − low rate": association.high_minus_low_rate,
                "Mean score given positive label": window.positive_score_mean,
                "Mean score given negative label": window.negative_score_mean,
                "Conditional score separation": (
                    window.conditional_score_separation
                ),
            }
        )
    st.markdown("#### Conditional relationship indicators")
    st.dataframe(
        pd.DataFrame(association_rows),
        width="stretch",
        hide_index=True,
    )


def _render_synthetic_concept_comparison(evaluation: ConceptDriftEvaluation) -> None:
    synthetic = evaluation.synthetic
    st.markdown("#### Synthetic controlled concept-drift demonstration")
    st.warning(synthetic.status)
    st.info(synthetic.intervention_description)
    change_columns = st.columns(4)
    change_columns[0].metric(
        "Affected labels",
        f"{synthetic.affected_sample_count:,}",
    )
    change_columns[1].metric(
        "Positive prevalence change",
        f"{synthetic.prevalence_change:+.3f}",
    )
    change_columns[2].metric(
        "Input features changed",
        "No" if synthetic.input_features_unchanged else "Yes",
    )
    change_columns[3].metric("Deterministic seed", synthetic.random_seed)

    synthetic_rows = _concept_window_rows((synthetic.reference, synthetic.synthetic))
    st.dataframe(pd.DataFrame(synthetic_rows), width="stretch", hide_index=True)
    chart_rows = []
    for window in (synthetic.reference, synthetic.synthetic):
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            value = getattr(window.metrics, metric)
            if value is not None:
                chart_rows.append(
                    {
                        "Evaluation": window.data_category,
                        "Metric": metric.replace("_", " ").title(),
                        "Value": value,
                    }
                )
    if chart_rows:
        chart = px.bar(
            pd.DataFrame(chart_rows),
            x="Metric",
            y="Value",
            color="Evaluation",
            barmode="group",
            range_y=[0, 1],
            template="plotly_dark",
            title="Fixed-model metrics before and after the synthetic intervention",
        )
        chart.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="",
            yaxis_title="Score",
        )
        st.plotly_chart(chart, width="stretch")

    rate_rows = []
    for window in (synthetic.reference, synthetic.synthetic):
        association = window.feature_label_association
        rate_rows.extend(
            [
                {
                    "Evaluation": window.data_category,
                    "Feature stratum": "High feature value",
                    "Positive-label rate": association.high_positive_rate,
                },
                {
                    "Evaluation": window.data_category,
                    "Feature stratum": "Low feature value",
                    "Positive-label rate": association.low_positive_rate,
                },
            ]
        )
    rate_chart = px.bar(
        pd.DataFrame(rate_rows),
        x="Feature stratum",
        y="Positive-label rate",
        color="Evaluation",
        barmode="group",
        range_y=[0, 1],
        template="plotly_dark",
        title=f"Label-feature association for {synthetic.feature_name}",
    )
    rate_chart.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        yaxis_title="Positive-label proportion",
    )
    st.plotly_chart(rate_chart, width="stretch")
    st.caption(f"Synthetic dataset ID: `{synthetic.dataset_id}`")


page_heading(
    "Hydraulic MLOps monitoring",
    "Offline model-performance and input-drift analysis. Neither section "
    "collects or presents live production telemetry.",
)

st.warning(
    "No genuine production inference data or labelled production outcomes are "
    "connected. Results are retrospective UCI benchmark evaluations or clearly "
    "labelled synthetic drift."
)

st.subheader("Model Performance Monitoring")
st.caption(
    "Performance monitoring requires ground-truth labels. This module "
    "re-evaluates the saved Random Forest on the fixed, labelled UCI test "
    "partition; it does not train a model or use production observations."
)
with st.expander("Configure warning thresholds", expanded=False):
    st.caption(
        "Defaults are illustrative dashboard settings, not validated "
        "operational SLOs or production alert policies."
    )
    warning_thresholds = {}
    threshold_columns = st.columns(len(PERFORMANCE_METRICS))
    for column, metric in zip(threshold_columns, PERFORMANCE_METRICS, strict=True):
        warning_thresholds[metric] = column.number_input(
            f"{metric.replace('_', ' ').title()} warning threshold",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_WARNING_THRESHOLDS[metric],
            step=0.01,
            key=f"hydraulic_performance_threshold_{metric}",
        )

if st.button(
    "Run retrospective performance evaluation",
    type="primary",
    key="hydraulic_performance_evaluate",
):
    st.session_state.pop("hydraulic_performance_evaluation", None)
    try:
        with st.spinner(
            "Verifying the saved model and evaluating the fixed UCI test partition..."
        ):
            evaluation = evaluate_hydraulic_performance()
    except (PerformanceEvaluationError, DatasetIntegrityError, OSError) as exc:
        st.error(f"Performance evaluation could not be completed: {exc}")
    else:
        st.session_state["hydraulic_performance_evaluation"] = evaluation

stored_performance = st.session_state.get("hydraulic_performance_evaluation")
if isinstance(stored_performance, PerformanceEvaluation):
    _render_performance_evaluation(stored_performance, warning_thresholds)
else:
    st.info(
        "Run the retrospective evaluation to calculate metrics from the "
        "verified labelled test partition."
    )
_render_mlflow_history()

st.divider()
st.subheader("Data Drift Detection")
st.caption(
    "Offline data-drift demonstration using the existing 112-feature hydraulic "
    "schema. Data drift is not model-performance degradation."
)

comparison_options = {
    DriftDataCategory.RETROSPECTIVE_BENCHMARK.value: DriftDataCategory.RETROSPECTIVE_BENCHMARK,
    DriftDataCategory.SYNTHETIC_CONTROLLED.value: DriftDataCategory.SYNTHETIC_CONTROLLED,
}
selected_category_label = st.selectbox(
    "Comparison data category",
    options=list(comparison_options),
    help=(
        "Neither option is production telemetry. The synthetic variant applies "
        "a deterministic gain to PS1 cycle-summary features."
    ),
)
selected_category = comparison_options[selected_category_label]
stored_analysis = st.session_state.get("hydraulic_drift_analysis")

if st.button("Run drift analysis", type="primary"):
    st.session_state.pop("hydraulic_drift_analysis", None)
    st.session_state.pop("hydraulic_drift_frames", None)
    stored_analysis = None
    try:
        with st.spinner(
            "Loading verified sensor data and calibrating against reference blocks..."
        ):
            demo_frames = _cached_drift_demo_frames()
            if selected_category == DriftDataCategory.RETROSPECTIVE_BENCHMARK:
                comparison = demo_frames.retrospective
                comparison_dataset_id = demo_frames.retrospective_dataset_id
            else:
                comparison = demo_frames.synthetic
                comparison_dataset_id = demo_frames.synthetic_dataset_id
            analysis = analyze_drift(
                demo_frames.reference,
                comparison,
                reference_dataset_id=demo_frames.reference_dataset_id,
                comparison_dataset_id=comparison_dataset_id,
                comparison_data_category=selected_category,
            )
    except DatasetIntegrityError as exc:
        st.error(f"Verified UCI dataset is unavailable or invalid: {exc}")
    else:
        st.session_state["hydraulic_drift_analysis"] = analysis
        st.session_state["hydraulic_drift_frames"] = demo_frames
        stored_analysis = analysis

if (
    isinstance(stored_analysis, DriftAnalysis)
    and stored_analysis.comparison_data_category == selected_category.value
):
    analysis = stored_analysis
    demo_frames = st.session_state["hydraulic_drift_frames"]
    st.divider()
    st.subheader("Drift analysis result")
    if analysis.flagged_feature_count:
        st.warning(
            f"{analysis.status}: {analysis.flagged_feature_count} of "
            f"{len(analysis.features)} features exceeded their reference-calibrated "
            "KS alert thresholds."
        )
    else:
        st.success(
            f"{analysis.status}: no features exceeded their "
            "reference-calibrated KS alert thresholds."
        )

    metric_columns = st.columns(3)
    metric_columns[0].metric("Drift status", analysis.status)
    metric_columns[1].metric("Evaluated features", len(analysis.features))
    metric_columns[2].metric("Flagged features", analysis.flagged_feature_count)

    st.markdown("#### Dataset provenance")
    st.caption(f"Reference category: {analysis.reference_data_category}")
    st.code(analysis.reference_dataset_id, language=None)
    st.caption(
        f"Reference rows: {analysis.reference_sample_count:,} · "
        f"UCI source cycles {demo_frames.reference_cycle_range[0]}–"
        f"{demo_frames.reference_cycle_range[1]}"
    )
    st.caption(f"Comparison category: {analysis.comparison_data_category}")
    st.code(analysis.comparison_dataset_id, language=None)
    if selected_category == DriftDataCategory.SYNTHETIC_CONTROLLED:
        st.info(demo_frames.synthetic_transformation)
        st.caption(
            f"Comparison rows: {analysis.comparison_sample_count:,} · "
            f"{demo_frames.synthetic_source_description}"
        )
    else:
        st.caption(
            f"Comparison rows: {analysis.comparison_sample_count:,} · "
            f"UCI source cycles {demo_frames.comparison_cycle_range[0]}–"
            f"{demo_frames.comparison_cycle_range[1]}"
        )

    st.markdown("#### Feature-level results")
    st.dataframe(
        analysis.to_frame(),
        width="stretch",
        hide_index=True,
    )

    feature_names = [feature.feature_name for feature in analysis.features]
    feature_names.sort(
        key=lambda name: next(
            item.ks_statistic for item in analysis.features if item.feature_name == name
        ),
        reverse=True,
    )
    selected_feature_name = st.selectbox(
        "Feature distribution comparison",
        options=feature_names,
        key="hydraulic_drift_feature",
    )
    selected_feature = next(
        feature
        for feature in analysis.features
        if feature.feature_name == selected_feature_name
    )
    reference_values = demo_frames.reference[selected_feature_name]
    comparison_values = (
        demo_frames.retrospective[selected_feature_name]
        if selected_category == DriftDataCategory.RETROSPECTIVE_BENCHMARK
        else demo_frames.synthetic[selected_feature_name]
    )
    distribution = pd.DataFrame(
        {
            "Value": list(reference_values) + list(comparison_values),
            "Dataset": (
                [analysis.reference_data_category] * len(reference_values)
                + [analysis.comparison_data_category] * len(comparison_values)
            ),
        }
    )
    figure = px.histogram(
        distribution,
        x="Value",
        color="Dataset",
        barmode="overlay",
        histnorm="probability density",
        opacity=0.6,
        title=selected_feature_name,
        labels={"Value": selected_feature_name},
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        f"KS statistic: {selected_feature.ks_statistic:.4f} · "
        f"Wasserstein distance: {selected_feature.wasserstein_distance:.6g} · "
        f"Block-calibrated p-value: "
        f"{selected_feature.block_calibrated_p_value:.4g} · "
        f"BH-adjusted q-value: {selected_feature.bh_adjusted_q_value:.4g} · "
        f"Statistically significant after BH: "
        f"{selected_feature.statistically_significant} · "
        f"Calibrated alert: {selected_feature.alert_status}"
    )

    with st.expander("Methodology, provenance, and limitations"):
        st.markdown(
            f"""
            - **Feature contract:** exact API schema of {len(FEATURE_NAMES)} ordered
              sensor-summary features; values are compared before model inference.
            - **Reference:** only the existing chronological training partition.
            - **Comparison:** labelled as **{analysis.comparison_data_category}**;
              never production telemetry.
            - **Effect sizes:** two-sample KS statistic and 1-D Wasserstein distance.
            - **Statistical evidence:** p-values use moving-block bootstrap
              reference-versus-reference null samples; BH correction is applied
              across the {len(analysis.features)} features for this analysis.
            - **Alert:** KS statistic exceeds its per-feature
              {analysis.alert_quantile:.0%} reference-bootstrap threshold.
            - **Calibration:** contiguous {analysis.block_size}-cycle blocks,
              {analysis.bootstrap_replicates:,} bootstrap replicates, random seed
              {analysis.random_seed}; FDR alpha {analysis.fdr_alpha:g}.
            """
        )

        st.caption(analysis.calibration_note)
        st.caption(
            "The UCI benchmark contains one rig, no independent run identifiers, "
            "and strongly autocorrelated chronological cycles. Block size does not "
            "prove independence or stationarity; bootstrap p/q-values and alert "
            "thresholds are exploratory. BH assumptions may also be affected by "
            "correlated sensor features. Input drift alone does not establish "
            "model-performance degradation; delayed labels are required for that."
        )
        st.caption(
            "No drift analysis is written to the report-history database, model "
            "registry, or MLflow. The app does not collect or persist API requests."
        )
else:
    st.info(
        "Choose a clearly labelled comparison category, then run the analysis. "
        "The verified UCI dataset is loaded only when requested."
    )

st.markdown(
    """
    **Categories**
    - Reference training data: UCI training cycles used as the fixed baseline.
    - Retrospective chronological benchmark data: held-out later UCI cycles;
      historical benchmark, not production observations.
    - Synthetic controlled drift data: a deterministic perturbation of a
      reference-training subset; simulated, not observed.
    """
)

st.divider()
st.subheader("Concept Drift Detection")
st.caption(
    "This offline analysis examines labelled chronological windows with the "
    "existing fixed Random Forest. Input-distribution drift remains in the "
    "separate Data Drift section above."
)
if st.button(
    "Run retrospective concept-drift analysis",
    type="primary",
    key="hydraulic_concept_drift_evaluate",
):
    st.session_state.pop("hydraulic_concept_drift_evaluation", None)
    try:
        with st.spinner(
            "Verifying the saved model and analysing labelled held-out test cycles..."
        ):
            concept_evaluation = evaluate_hydraulic_concept_drift()
    except (ConceptDriftError, DatasetIntegrityError, OSError) as exc:
        st.error(f"Concept-drift analysis could not be completed: {exc}")
    else:
        st.session_state["hydraulic_concept_drift_evaluation"] = concept_evaluation

stored_concept_evaluation = st.session_state.get(
    "hydraulic_concept_drift_evaluation"
)
if isinstance(stored_concept_evaluation, ConceptDriftEvaluation):
    concept_evaluation = stored_concept_evaluation
    retrospective = concept_evaluation.retrospective
    status_columns = st.columns(3)
    status_columns[0].metric("Retrospective status", retrospective.status)
    status_columns[1].metric(
        "Chronological windows",
        len(retrospective.windows),
    )
    status_columns[2].metric(
        "Held-out test cycles",
        f"{concept_evaluation.test_sample_count:,}",
    )
    st.info(retrospective.support_note)
    st.caption(retrospective.windowing_method)
    st.markdown("#### Retrospective chronological comparison")
    _render_concept_window_metrics(retrospective.windows)

    st.markdown("#### Model and dataset provenance")
    st.caption(
        f"Category: {retrospective.dataset_category} · "
        f"Dataset: {concept_evaluation.dataset_name} "
        f"(DOI {concept_evaluation.dataset_doi})"
    )
    st.caption(
        f"Dataset ID: `{retrospective.dataset_id}` · "
        f"Cycles {concept_evaluation.test_cycle_id_start}–"
        f"{concept_evaluation.test_cycle_id_end} · "
        f"{concept_evaluation.test_sample_count:,} labelled cycles"
    )
    st.caption(
        f"Model: {concept_evaluation.model_family} · "
        f"Comparison: `{concept_evaluation.comparison_id}` · "
        f"Decision threshold: {concept_evaluation.decision_threshold:.6g}"
    )
    st.caption(
        f"Positive class: {concept_evaluation.positive_class_definition} "
        f"Test used for model/threshold selection: "
        f"{concept_evaluation.test_used_for_model_or_threshold_selection}"
    )
    st.caption(
        f"Evaluation timestamp (UTC): "
        f"{concept_evaluation.evaluation_timestamp.isoformat()} · "
        f"Source archive SHA-256: `{concept_evaluation.archive_sha256}`"
    )
    _render_synthetic_concept_comparison(concept_evaluation)

    with st.expander("Methodology, evidence, and limitations"):
        st.markdown(
            """
            - **Input distribution P(X):** assessed separately by the existing
              112-feature Data Drift section; input drift is not treated as
              concept drift here.
            - **Label prevalence P(Y):** shown separately from conditional
              relationship signals.
            - **Uncertainty:** nominal 95% Wilson intervals are shown for
              prevalence, accuracy, precision, recall, and feature-stratified
              label rates when denominators are available.
            - **Conditional relationship P(Y|X):** compared descriptively using
              fixed-model performance, class-conditional prediction-score
              separation, and positive-label rates above/below one fixed
              PS1-mean cutpoint. PS1 mean is the prespecified synthetic
              intervention variable, not a feature selected by retrospective
              scanning. These indicators do not prove concept drift.
            - **Retrospective data:** only the held-out UCI test partition is
              used, divided once into two contiguous near-equal windows.
              The 100-cycle support floor is not a statistical power guarantee.
              Training performance is in-sample; validation was used for model
              and threshold selection, so neither is used as an unbiased
              chronological reference.
            - **Synthetic experiment:** paired labels are swapped across the
              fixed PS1-mean groups. Features and global prevalence remain
              unchanged. This demonstrates a controlled relationship change,
              not production behaviour.
            """
        )
        st.caption(
            "The UCI benchmark contains one rig, no independent run identifiers, "
            "strong temporal autocorrelation, and a limited held-out test sample. "
            "Wilson intervals assume independent Bernoulli observations and do "
            "not adjust for temporal autocorrelation, so they are nominal only. "
            "A change in prevalence, input distributions, or model performance "
            "alone cannot establish a change in P(Y|X). Synthetic label "
            "interventions are demonstrations, not real-world evidence. "
            "Independent labelled production observations and run/time metadata "
            "are required for genuine production concept-drift monitoring."
        )
        st.caption(
            "The fixed model is loaded read-only. No retraining, threshold "
            "tuning, persistence, API telemetry collection, artifact updates, or "
            "MLflow writes are performed."
        )
else:
    st.info(
        "Run the analysis to compare the held-out chronological benchmark and "
        "a clearly labelled synthetic relationship-shift demonstration."
    )
