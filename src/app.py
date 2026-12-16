"""Streamlit starter for the AdmitGuide counselor."""

from __future__ import annotations

import streamlit as st

from src.schemas import StudentProfile


def render_profile_sidebar(profile: StudentProfile) -> None:
    """Render the profile and four-university aggregate preview area."""
    st.sidebar.subheader("Student profile")
    st.sidebar.write(profile.model_dump())
    st.sidebar.caption("Merit previews are available after the deterministic tools merge.")
    for university in ("NUST", "FAST-NUCES", "COMSATS", "Air University (AU)"):
        st.sidebar.metric(university, "—")


def main() -> None:
    st.set_page_config(page_title="AdmitGuide", layout="wide")
    st.title("AdmitGuide — University Admissions Counselling")
    profile = st.session_state.get("profile", StudentProfile())
    render_profile_sidebar(profile)
    if st.sidebar.button("Reset Session"):
        st.session_state.clear()
        st.rerun()

    st.info("Counselor integration is a starter scaffold. Verify current information with official sources.")
    prompt = st.chat_input("Ask about NUST, FAST-NUCES, COMSATS, or Air University")
    if prompt:
        st.chat_message("user").markdown(prompt)
        st.chat_message("assistant").markdown(
            "Not found in prospectus.\n\nThis is non-binding guidance and does not guarantee admission."
        )


if __name__ == "__main__":
    main()
