"""Shared visual helpers for Streamlit pages."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

THEME_PATH = Path(__file__).resolve().parent / "styles" / "theme.css"


def apply_theme() -> None:
    """Apply the shared dark enterprise theme."""
    css = THEME_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_heading(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)
