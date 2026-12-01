"""Search and download persisted laboratory reports."""

import json

import pandas as pd
import streamlit as st

from frontend.reporting import (
    ReportPDFUnavailableError,
    ReportStorageError,
    ReportStore,
)
from frontend.reporting.domains import DOMAIN_BY_KEY, LEGACY_DOMAIN_TITLE
from frontend.ui import page_heading

page_heading(
    "Report history",
    "Search saved reports, inspect their source data, and download their PDFs.",
)

store = ReportStore()
filter_col, sample_col = st.columns(2)
with filter_col:
    report_id_query = st.text_input("Search report ID")
with sample_col:
    sample_id_query = st.text_input("Search sample ID")

try:
    entries = store.list_reports(
        report_id_query=report_id_query,
        sample_id_query=sample_id_query,
    )
except ReportStorageError as exc:
    st.error(f"Report history could not be loaded: {exc}")
    entries = []

if not entries:
    st.info("No saved reports match these filters.")
else:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Report ID": entry.report_id,
                    "Sample ID": entry.sample_id,
                    "Domain": (
                        DOMAIN_BY_KEY[entry.domain_id].title
                        if entry.domain_id in DOMAIN_BY_KEY
                        else LEGACY_DOMAIN_TITLE
                    ),
                    "Created": entry.created_at,
                    "Status": entry.status,
                    "PDF": "Available" if entry.pdf_available else "Missing",
                }
                for entry in entries
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    selected_id = st.selectbox(
        "Select a report to inspect",
        options=[entry.report_id for entry in entries],
        format_func=lambda report_id: next(
            (
                f"{entry.report_id} · Sample {entry.sample_id}"
                for entry in entries
                if entry.report_id == report_id
            ),
            report_id,
        ),
    )
    selected = next(entry for entry in entries if entry.report_id == selected_id)
    st.subheader(selected.report.title)
    domain_title = (
        DOMAIN_BY_KEY[selected.domain_id].title
        if selected.domain_id in DOMAIN_BY_KEY
        else LEGACY_DOMAIN_TITLE
    )
    st.caption(
        f"Report ID: `{selected.report_id}` · Sample ID: `{selected.sample_id}` · "
        f"Domain: **{domain_title}** · Created: {selected.created_at} · "
        f"Status: **{selected.status}**"
    )
    with st.expander("Report details", expanded=True):
        metadata = selected.report.metadata
        st.markdown(f"**Laboratory:** {metadata.get('laboratory_name', '')}")
        st.markdown(f"**Test date:** {metadata.get('test_date', '')}")
        st.markdown(
            f"**Sample description:** {metadata.get('sample_description', '')}"
        )
        st.markdown(
            f"**Prepared by:** {metadata.get('prepared_by') or 'Not provided'}"
        )
        st.markdown(
            f"**Reviewer:** {metadata.get('reviewer') or 'Not provided'}"
        )
        try:
            domain_context = json.loads(metadata.get("domain_context", "{}"))
        except json.JSONDecodeError:
            domain_context = {}
        domain = DOMAIN_BY_KEY.get(selected.domain_id)
        if domain and domain.context_fields:
            st.markdown("**Domain details**")
            for field in domain.context_fields:
                st.markdown(
                    f"- **{field.label}:** "
                    f"{domain_context.get(field.key) or 'Not provided'}"
                )
        for label, key in (
            ("Materials and equipment", "materials"),
            ("Methodology", "procedure"),
        ):
            try:
                values = json.loads(metadata.get(key, "[]"))
            except json.JSONDecodeError:
                values = []
            st.markdown(f"**{label}:**")
            if values:
                for value in values:
                    st.markdown(f"- {value}")
            else:
                st.caption("Not provided.")
        st.markdown(
            "**Measurement values** are supplied data. Generated report "
            "sections are backend-generated narrative, not experimental evidence."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Measurement": measurement.name,
                        "Value": measurement.value,
                        "Unit": measurement.unit,
                        "Source": selected.measurement_sources.get(
                            measurement.name,
                            "unspecified",
                        ).title(),
                        "Configured comparison": selected.reference_assessments.get(
                            measurement.name,
                            "Not configured",
                        ),
                    }
                    for measurement in selected.report.measurements
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        for section in selected.report.sections:
            st.markdown(f"### {section.name.value.replace('_', ' ').title()}")
            st.write(section.content)
        st.caption(f"Report backend: `{selected.report.model_id}`")

    try:
        pdf_data = store.read_pdf(selected.report_id)
    except ReportPDFUnavailableError as exc:
        st.warning(f"PDF download is unavailable: {exc}")
    except ReportStorageError as exc:
        st.error(f"Could not read this report's PDF: {exc}")
    else:
        st.download_button(
            "Download saved PDF",
            data=pdf_data,
            file_name=f"laboratory-report-{selected.report_id}.pdf",
            mime="application/pdf",
            key=f"history_download_{selected.report_id}",
        )
