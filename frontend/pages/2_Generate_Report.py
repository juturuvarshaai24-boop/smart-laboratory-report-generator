"""Create a domain-aware report, review it, then explicitly save its PDF."""

import json
from datetime import date

import pandas as pd
import streamlit as st

from frontend.reporting import (
    DOMAIN_BY_KEY,
    DOMAINS,
    GeneratedReport,
    ReportInputError,
    ReportPDFUnavailableError,
    ReportStorageError,
    ReportStore,
    generate_report,
    save_generated_report,
)
from frontend.reporting.domains import LEGACY_REPORT_TEMPLATE
from frontend.ui import page_heading
from model.units import CANONICAL_UNITS

page_heading(
    "Generate a laboratory report",
    "Select a laboratory domain, record only observed information, review the "
    "draft, then save it to report history.",
)

store = ReportStore()
domain_options = {domain.title: domain.key for domain in DOMAINS}
selected_title = st.selectbox(
    "Laboratory domain",
    options=list(domain_options),
    help="Domain templates define field labels and compatible units; they do "
    "not assert reference standards.",
)
domain_key = domain_options[selected_title]
domain = DOMAIN_BY_KEY[domain_key]
if st.session_state.get("active_report_domain") != domain_key:
    st.session_state.pop("pending_report", None)
    st.session_state["active_report_domain"] = domain_key

st.caption(domain.description)
custom_count = st.selectbox(
    "Additional custom measurements",
    options=range(6),
    index=0,
    help="Optional custom measurements are validated against the shared unit registry.",
)
custom_unit_options = [
    "Select unit",
    *sorted(unit for unit in CANONICAL_UNITS if unit),
    "unitless",
]

with st.form("laboratory_report_form", clear_on_submit=False):
    st.subheader("Report and sample")
    title_col, objective_col = st.columns(2)
    with title_col:
        title = st.text_input("Report title *", placeholder=selected_title)
        sample_id = st.text_input("Sample ID *", placeholder="e.g. SAMPLE-2026-001")
        laboratory_name = st.text_input("Laboratory name *")
    with objective_col:
        objective = st.text_input(
            "Test objective *",
            value=domain.default_objective,
            key=f"report_objective_{domain.key}",
        )
        test_date = st.date_input("Test date *", value=date.today())
        sample_description = st.text_area(
            "Sample description *",
            placeholder="Describe the submitted sample.",
            height=95,
        )

    st.subheader("Domain details")
    domain_context: dict[str, str] = {}
    if domain.context_fields:
        context_columns = st.columns(min(len(domain.context_fields), 2))
        for index, field in enumerate(domain.context_fields):
            with context_columns[index % len(context_columns)]:
                domain_context[field.key] = st.text_input(
                    field.label,
                    help=field.help_text or None,
                    key=f"domain_context_{domain.key}_{field.key}",
                )
    prepared_by_col, reviewer_col = st.columns(2)
    with prepared_by_col:
        prepared_by = st.text_input("Prepared by")
    with reviewer_col:
        reviewer = st.text_input("Reviewer")

    st.subheader("Materials and methodology")
    st.caption("Record only materials and steps actually used.")
    materials_text = st.text_area(
        "Materials and equipment (one item per line)",
        placeholder="No materials recorded unless entered here.",
    )
    procedure_text = st.text_area(
        "Methodology / procedure (one step per line)",
        placeholder="No procedure recorded unless entered here.",
    )

    st.subheader("Measurements")
    st.caption(
        "All domain measurements are optional. A supplied value must have a "
        "valid unit and be labeled measured or calculated. No scientific ranges "
        "are assumed."
    )
    measurements: list[dict[str, object]] = []
    for measurement_field in domain.measurements:
        st.markdown(f"**{measurement_field.label}**")
        value_col, unit_col, source_col = st.columns([2, 1, 1])
        with value_col:
            value = st.number_input(
                f"{measurement_field.label} value",
                key=f"domain_value_{domain.key}_{measurement_field.key}",
                value=None,
                step=0.1,
                format="%.8g",
                placeholder="Optional",
            )
        options = list(measurement_field.units)
        if len(options) > 1:
            options = ["Select unit", *options]
            default_index = 0
        else:
            default_index = 0
        with unit_col:
            selected_unit = st.selectbox(
                f"{measurement_field.label} unit",
                options=options,
                index=default_index,
                format_func=lambda item: item or "unitless",
                key=f"domain_unit_{domain.key}_{measurement_field.key}",
            )
        with source_col:
            source = st.selectbox(
                f"{measurement_field.label} source",
                ("Measured", "Calculated"),
                key=f"domain_source_{domain.key}_{measurement_field.key}",
            )
        unit = None if selected_unit == "Select unit" else selected_unit
        if value is not None:
            measurements.append(
                {
                    "field_key": measurement_field.key,
                    "name": measurement_field.label,
                    "value": value,
                    "unit": unit,
                    "source": source.lower(),
                }
            )

    for index in range(custom_count):
        st.markdown(f"**Custom measurement {index + 1}**")
        name_col, value_col, unit_col, source_col = st.columns([2, 1, 1, 1])
        with name_col:
            name = st.text_input(
                "Measurement name",
                key=f"custom_name_{index}",
                placeholder="Optional",
            )
        with value_col:
            value = st.number_input(
                "Measurement value",
                key=f"custom_value_{index}",
                value=None,
                step=0.1,
                format="%.8g",
                placeholder="Optional",
            )
        with unit_col:
            selected_unit = st.selectbox(
                "Measurement unit",
                custom_unit_options,
                key=f"custom_unit_{index}",
            )
        with source_col:
            source = st.selectbox(
                "Measurement source",
                ("Measured", "Calculated"),
                key=f"custom_source_{index}",
            )
        if name.strip() or value is not None or selected_unit != "Select unit":
            measurements.append(
                {
                    "name": name,
                    "value": value,
                    "unit": (
                        None
                        if selected_unit == "Select unit"
                        else ("" if selected_unit == "unitless" else selected_unit)
                    ),
                    "source": source.lower(),
                }
            )

    preview_submitted = st.form_submit_button(
        "Generate report preview",
        type="primary",
        use_container_width=True,
    )

if preview_submitted:
    st.session_state.pop("pending_report", None)
    raw_input = {
        "domain": domain.key,
        "title": title,
        "objective": objective,
        "sample_id": sample_id,
        "laboratory_name": laboratory_name,
        "test_date": test_date.isoformat(),
        "sample_description": sample_description,
        "materials": materials_text,
        "procedure": procedure_text,
        "prepared_by": prepared_by,
        "reviewer": reviewer,
        "domain_context": domain_context,
        "measurements": measurements,
    }
    try:
        st.session_state["pending_report"] = generate_report(raw_input)
        st.session_state.pop("current_report_id", None)
    except ReportInputError as exc:
        st.error("Please correct the following report input issues:")
        for issue in exc.issues:
            st.markdown(f"- {issue}")

pending_report = st.session_state.get("pending_report")
if pending_report:
    st.divider()
    st.subheader("Review report preview")
    st.info(
        "Preview only — it has not been saved to history. Verify every supplied "
        "value and its source before saving."
    )

    def show_report(report: GeneratedReport) -> None:
        metadata = report.report.metadata
        preview_domain = DOMAIN_BY_KEY.get(report.domain_id)
        template = (
            preview_domain.report_template
            if preview_domain
            else LEGACY_REPORT_TEMPLATE
        )
        st.markdown(f"### {report.report.title}")
        st.caption(
            f"{metadata.get('domain_title', 'General laboratory report')} · "
            f"{template.subtitle} · "
            f"Report ID: `{report.report_id}` · Sample: `{report.sample_id}` · "
            f"Status: **{report.report.status.value}**"
        )
        st.markdown(f"#### {template.sample_heading}")
        sample_details = {
            "Laboratory": metadata.get("laboratory_name") or "Not provided",
            "Test date": metadata.get("test_date") or "Not provided",
            "Sample description": metadata.get("sample_description") or "Not provided",
            "Prepared by": metadata.get("prepared_by") or "Not provided",
            "Reviewer": metadata.get("reviewer") or "Not provided",
        }
        for label, value in sample_details.items():
            st.markdown(f"**{label}:** {value}")

        try:
            context = json.loads(metadata.get("domain_context", "{}"))
        except json.JSONDecodeError:
            context = {}
        if preview_domain and preview_domain.context_fields:
            st.markdown(f"#### {template.context_heading}")
            for field in preview_domain.context_fields:
                st.markdown(
                    f"**{field.label}:** {context.get(field.key) or 'Not provided'}"
                )

        st.markdown(f"#### {template.results_heading}")
        recorded = [
            {
                "Measurement": measurement.name,
                "Value": measurement.value,
                "Unit": measurement.unit,
                "Source": report.measurement_sources.get(
                    measurement.name,
                    "unspecified",
                ).title(),
            }
            for measurement in report.report.measurements
        ]
        if recorded:
            st.table(
                pd.DataFrame(
                    recorded,
                    columns=["Measurement", "Value", "Unit", "Source"],
                ),
                border="horizontal",
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No measurements were provided; none have been inferred.")
        if report.reference_assessments:
            st.caption("Configured reference comparisons (informational only):")
            for name, assessment in report.reference_assessments.items():
                st.markdown(f"- **{name}:** {assessment}")

        st.markdown(f"#### {template.materials_heading}")
        st.write(
            ", ".join(json.loads(metadata.get("materials", "[]")))
            or "Not provided"
        )
        st.markdown(f"#### {template.methodology_heading}")
        procedure = json.loads(metadata.get("procedure", "[]"))
        if procedure:
            for step_number, step in enumerate(procedure, start=1):
                st.markdown(f"{step_number}. {step}")
        else:
            st.write("Not provided")

        st.markdown(f"#### {template.interpretation_heading}")
        if any(field.reference_range for field in domain.measurements):
            st.info(
                "Configured reference comparisons include their source and are "
                "informational only; they are not validated scientific decisions."
            )
        else:
            st.info(
                "Not configured. No domain-specific interpretation rules or "
                "sourced reference ranges are active; no evidence-based "
                "pass/fail conclusion is produced."
            )

        st.markdown(f"#### {template.narrative_heading}")
        st.caption(
            f"Backend: `{report.report.model_id}`. Narrative text is not a "
            "measurement, validated scientific interpretation, or "
            "domain-specific decision."
        )
        for section in report.report.sections:
            st.markdown(f"**{section.name.value.replace('_', ' ').title()}**")
            st.write(section.content)

        st.markdown("#### Quality validation")
        st.success("Structural and numeric validation passed.")
        st.caption(
            "Configured comparisons, if present, are informational and retain "
            "their stated source. This application does not certify methods or results."
        )

    show_report(pending_report)
    if st.button(
        "Save report and create PDF",
        type="primary",
        key=f"save_report_{pending_report.report_id}",
    ):
        try:
            save_generated_report(pending_report, store)
        except (ReportStorageError, OSError, RuntimeError) as exc:
            st.error(f"The report could not be saved: {exc}")
        else:
            st.session_state["current_report_id"] = pending_report.report_id
            st.session_state.pop("pending_report", None)
            st.success(f"Report {pending_report.report_id} saved to history.")
            st.rerun()

current_report_id = st.session_state.get("current_report_id")
if current_report_id and not pending_report:
    try:
        saved_entry = store.get(current_report_id)
    except ReportStorageError as exc:
        saved_entry = None
        st.error(f"Could not retrieve the saved report: {exc}")
    if saved_entry:
        saved_report = GeneratedReport(
            report_id=saved_entry.report_id,
            sample_id=saved_entry.sample_id,
            created_at=saved_entry.created_at,
            report=saved_entry.report,
            measurement_sources=saved_entry.measurement_sources,
            domain_id=saved_entry.domain_id,
            reference_assessments=saved_entry.reference_assessments,
        )
        st.divider()
        st.subheader("Saved report")
        st.success(f"Report {saved_report.report_id} is saved in report history.")
        try:
            pdf_data = store.read_pdf(saved_report.report_id)
        except ReportPDFUnavailableError as exc:
            st.warning(f"PDF download is unavailable: {exc}")
        except ReportStorageError as exc:
            st.error(f"Could not read the saved PDF: {exc}")
        else:
            st.download_button(
                "Download PDF",
                data=pdf_data,
                file_name=f"laboratory-report-{saved_report.report_id}.pdf",
                mime="application/pdf",
                key=f"download_report_{saved_report.report_id}",
            )
