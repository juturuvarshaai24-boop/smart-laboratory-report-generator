"""Streamlit entry point and application navigation."""

from pathlib import Path

import streamlit as st

from frontend.ui import apply_theme

FRONTEND_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Smart Laboratory | MLOps",
    page_icon=":material/science:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

pages = {
    "Workspace": [
        st.Page(
            FRONTEND_ROOT / "pages" / "1_Overview.py",
            title="Overview",
            icon=":material/dashboard:",
            url_path="overview",
            default=True,
        ),
        st.Page(
            FRONTEND_ROOT / "pages" / "2_Generate_Report.py",
            title="Generate report",
            icon=":material/description:",
            url_path="generate-report",
        ),
        st.Page(
            FRONTEND_ROOT / "pages" / "3_Report_History.py",
            title="Report history",
            icon=":material/history:",
            url_path="report-history",
        ),
    ],
    "MLOps": [
        st.Page(
            FRONTEND_ROOT / "pages" / "4_ML_Monitoring.py",
            title="ML monitoring",
            icon=":material/monitoring:",
            url_path="ml-monitoring",
        ),
        st.Page(
            FRONTEND_ROOT / "pages" / "5_Model_Registry.py",
            title="Model registry",
            icon=":material/inventory_2:",
            url_path="model-registry",
        ),
        st.Page(
            FRONTEND_ROOT / "pages" / "6_Experiments.py",
            title="Experiments",
            icon=":material/science:",
            url_path="experiments",
        ),
        st.Page(
            FRONTEND_ROOT / "pages" / "7_Governance.py",
            title="Governance",
            icon=":material/policy:",
            url_path="governance",
        ),
    ],
}

selected_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.markdown("## Smart Laboratory")
    st.caption("Report generation · Model operations")
    st.divider()
    st.caption("Multi-domain laboratory reports")

selected_page.run()
