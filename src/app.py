"""Streamlit interface for the AdmitGuide counselor."""

from __future__ import annotations

from html import escape
import os
import sys
from uuid import uuid4
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agent import run_counselor_turn
from src.safety import ADMISSION_REFUSAL, implies_admission_promise
from src.schemas import CounselorResponse, ProgramRecommendation, StudentProfile
from src.tools import MeritValidationError, calculate_merit, calculate_percentage

UNIVERSITIES = (
    ("NUST", "NET"),
    ("FAST-NUCES", "NU"),
    ("COMSATS", "NTS_NAT"),
    ("Air University", "AU_CBT"),
)
ENTRY_TESTS = ("NET", "NU", "NTS_NAT", "AU_CBT")
ADVISORY_DISCLAIMER = (
    "Admissions guidance is non-binding. Selection is not guaranteed; "
    "confirm current requirements with the university."
)
_UI_REFUSAL = f"{ADMISSION_REFUSAL} This guidance is non-binding."


def _safe_reply(reply: str) -> str:
    """Replace a reply that promises admission; keep negated disclaimers intact.

    "This guidance does not guarantee admission" is allowed, while
    "You are guaranteed admission" is replaced.
    """
    return _UI_REFUSAL if implies_admission_promise(reply) else reply


def configure_langsmith() -> bool:
    """Load optional local tracing settings without requiring a tracing key."""
    load_dotenv()
    os.environ.setdefault("LANGCHAIN_PROJECT", "AdmitGuide-G01")

    tracing_requested = os.getenv("LANGCHAIN_TRACING_V2", "").lower() in {
        "true",
        "1",
        "yes",
    }
    tracing_enabled = tracing_requested and bool(os.getenv("LANGCHAIN_API_KEY"))
    os.environ["LANGCHAIN_TRACING_V2"] = "true" if tracing_enabled else "false"
    return tracing_enabled


def _seed_profile_widgets(
    profile: StudentProfile, *, overwrite: bool = False
) -> None:
    values = {
        "matric_enabled": profile.matric_obtained is not None,
        "matric_obtained": profile.matric_obtained or 0.0,
        "matric_total": profile.matric_total,
        "fsc_enabled": profile.fsc_obtained is not None,
        "fsc_obtained": profile.fsc_obtained or 0.0,
        "fsc_total": profile.fsc_total,
        "fsc_part1_only": profile.fsc_part1_only,
        "entry_test_type": profile.entry_test_type or "Not set",
        "entry_test_enabled": profile.entry_test_obtained is not None,
        "entry_test_obtained": profile.entry_test_obtained or 0.0,
        "entry_test_total": profile.entry_test_total or 200.0,
        "preferred_fields": ", ".join(profile.preferred_fields),
        "preferred_cities": ", ".join(profile.preferred_cities),
        "budget_enabled": profile.max_annual_budget_pkr is not None,
        "annual_budget": profile.max_annual_budget_pkr or 0,
    }
    for key, value in values.items():
        if overwrite or key not in st.session_state:
            st.session_state[key] = value


def _tokens(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _profile_sidebar() -> StudentProfile:
    sidebar = st.sidebar
    sidebar.subheader("Student profile")
    sidebar.caption("Changes update the profile used for the next counselor turn.")

    matric_enabled = sidebar.checkbox("Matric marks available", key="matric_enabled")
    matric_obtained = None
    if matric_enabled:
        matric_obtained = sidebar.number_input(
            "Matric marks obtained",
            min_value=0.0,
            step=1.0,
            key="matric_obtained",
        )
    matric_total = sidebar.number_input(
        "Matric total marks", min_value=1.0, step=1.0, key="matric_total"
    )

    fsc_enabled = sidebar.checkbox("FSc marks available", key="fsc_enabled")
    fsc_obtained = None
    if fsc_enabled:
        fsc_obtained = sidebar.number_input(
            "FSc marks obtained",
            min_value=0.0,
            step=1.0,
            key="fsc_obtained",
        )
    fsc_total = sidebar.number_input(
        "FSc total marks", min_value=1.0, step=1.0, key="fsc_total"
    )
    fsc_part1_only = sidebar.checkbox(
        "FSc Part-I result only", key="fsc_part1_only"
    )

    selected_test = sidebar.selectbox(
        "Entry-test type", ("Not set", *ENTRY_TESTS), key="entry_test_type"
    )
    entry_test_enabled = sidebar.checkbox(
        "Entry-test marks available", key="entry_test_enabled"
    )
    entry_test_obtained = None
    entry_test_total = None
    if entry_test_enabled:
        entry_test_obtained = sidebar.number_input(
            "Entry-test marks obtained",
            min_value=0.0,
            step=1.0,
            key="entry_test_obtained",
        )
        entry_test_total = sidebar.number_input(
            "Entry-test total marks",
            min_value=1.0,
            step=1.0,
            key="entry_test_total",
        )

    preferred_fields = sidebar.text_input(
        "Preferred fields (comma-separated)", key="preferred_fields"
    )
    preferred_cities = sidebar.text_input(
        "Preferred cities (comma-separated)", key="preferred_cities"
    )
    budget_enabled = sidebar.checkbox(
        "Annual budget available", key="budget_enabled"
    )
    annual_budget = None
    if budget_enabled:
        annual_budget = sidebar.number_input(
            "Maximum annual budget (PKR)",
            min_value=0,
            step=10000,
            key="annual_budget",
        )

    updated_profile = StudentProfile(
        matric_obtained=matric_obtained,
        matric_total=matric_total,
        fsc_obtained=fsc_obtained,
        fsc_total=fsc_total,
        fsc_part1_only=fsc_part1_only,
        entry_test_type=None if selected_test == "Not set" else selected_test,
        entry_test_obtained=entry_test_obtained,
        entry_test_total=entry_test_total,
        preferred_fields=_tokens(preferred_fields),
        preferred_cities=_tokens(preferred_cities),
        max_annual_budget_pkr=annual_budget,
    )
    st.session_state["profile"] = updated_profile

    sidebar.markdown("**Live profile**")
    test_label = updated_profile.entry_test_type or "Entry test"
    for label, obtained, total in (
        ("Matric", updated_profile.matric_obtained, updated_profile.matric_total),
        ("FSc", updated_profile.fsc_obtained, updated_profile.fsc_total),
        (test_label, updated_profile.entry_test_obtained, updated_profile.entry_test_total),
    ):
        if obtained is not None:
            _render_score_line(label, obtained, total)
    if updated_profile.preferred_fields:
        sidebar.caption(f"Fields: {', '.join(updated_profile.preferred_fields)}")
    if updated_profile.preferred_cities:
        sidebar.caption(f"Cities: {', '.join(updated_profile.preferred_cities)}")
    if updated_profile.max_annual_budget_pkr is not None:
        sidebar.caption(
            f"Annual budget: PKR {updated_profile.max_annual_budget_pkr:,}"
        )

    _render_aggregate_previews(updated_profile)
    return updated_profile


def _render_score_line(label: str, obtained: float, total: float | None) -> None:
    """Show a score with its percentage, or a warning when the pair is invalid."""
    try:
        percentage = calculate_percentage(obtained, total, label)
    except MeritValidationError as exc:
        st.sidebar.warning(
            f"{label}: {obtained:g}/{total if total is None else f'{total:g}'} is not valid. "
            f"{exc} These marks will not be used."
        )
        return
    st.sidebar.caption(f"{label}: {obtained:g}/{total:g} ({percentage:.1f}%)")


def _render_aggregate_previews(profile: StudentProfile) -> None:
    sidebar = st.sidebar
    sidebar.markdown("**Deterministic aggregate previews**")
    if profile.matric_obtained is None or profile.fsc_obtained is None:
        for university, _ in UNIVERSITIES:
            sidebar.metric(university, "—")
        sidebar.caption("Enter Matric and FSc marks to preview aggregates.")
        return

    if profile.entry_test_obtained is None or profile.entry_test_total is None:
        for university, _ in UNIVERSITIES:
            sidebar.metric(university, "—")
        sidebar.caption("Enter the relevant entry-test marks to preview aggregates.")
        return

    for university, required_test in UNIVERSITIES:
        if profile.entry_test_type != required_test:
            sidebar.metric(university, "—")
            sidebar.caption(f"Select the {required_test} result for this preview.")
            continue
        try:
            aggregate = calculate_merit(university, profile)
        except MeritValidationError as exc:
            # Invalid or ambiguous marks: explain instead of crashing the page,
            # and never show an invented value.
            sidebar.metric(university, "—")
            sidebar.caption(_friendly_preview_error(str(exc)))
            continue
        sidebar.metric(university, f"{aggregate:.2f}%")


def _friendly_preview_error(message: str) -> str:
    message = message.replace("the student's", "your")
    if "Part-1 total is missing or ambiguous" in message:
        return (
            "Enter your FSc Part-1 total (for example 550) to preview this "
            "aggregate; 1100 is the full-FSc total."
        )
    return f"Check your marks: {message}"


def _render_recommendation_card(recommendation: ProgramRecommendation) -> None:
    tier_styles = {
        "High Chance": ("#e7f6ec", "#176b35"),
        "Borderline": ("#fff4d6", "#8a5a00"),
        "Reach": ("#fde8e7", "#a12622"),
        "Ineligible": ("#eceff3", "#394452"),
    }
    background, foreground = tier_styles[recommendation.eligibility_tier]
    historical = (
        f"{recommendation.historical_closing_merit:.2f}% (historical)"
        if recommendation.historical_closing_merit is not None
        else "Not available"
    )
    annual_fee = (
        f"PKR {recommendation.annual_fee_pkr:,}"
        if recommendation.annual_fee_pkr is not None
        else "Not available"
    )
    st.markdown(
        f"""
        <div style="background:{background};border-left:6px solid {foreground};
                    border-radius:8px;padding:1rem;margin:.5rem 0">
          <strong style="color:{foreground}">{escape(recommendation.eligibility_tier)}</strong>
          <h4 style="margin:.35rem 0">{escape(recommendation.university)} — {escape(recommendation.program_name)}</h4>
          <div>Campus: {escape(recommendation.campus)}</div>
          <div>Calculated aggregate: {recommendation.calculated_aggregate:.2f}%</div>
          <div>Historical closing merit: {historical}</div>
          <div>Annual fee (as stated): {annual_fee}</div>
          <p>{escape(recommendation.reasoning)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Evidence: {recommendation.citation}")


def _render_response(response: CounselorResponse) -> None:
    reply = _safe_reply(response.reply_markdown)
    lowered_reply = reply.lower()
    st.markdown(reply)
    if response.citations:
        with st.expander("Sources and citations"):
            for citation in response.citations:
                st.markdown(f"- {citation}")
    if response.recommendations:
        st.subheader("Program recommendations")
        for recommendation in response.recommendations:
            _render_recommendation_card(recommendation)
    if response.recommendations or "eligib" in lowered_reply:
        st.info(ADVISORY_DISCLAIMER)


def _reset_session() -> None:
    st.session_state.clear()


def main() -> None:
    st.set_page_config(page_title="AdmitGuide", layout="wide")
    tracing_enabled = configure_langsmith()
    st.title("AdmitGuide — University Admissions Counselling")
    st.caption("Grounded, non-binding guidance for university planning.")
    if os.getenv("LANGCHAIN_TRACING_V2") == "false" and os.getenv(
        "LANGCHAIN_API_KEY"
    ):
        st.caption("LangSmith tracing is disabled in this session.")
    elif not tracing_enabled:
        st.caption("Offline mode: optional LangSmith tracing is disabled.")

    if "_pending_profile" in st.session_state:
        pending_profile = st.session_state.pop("_pending_profile")
        _seed_profile_widgets(pending_profile, overwrite=True)
    profile = st.session_state.get("profile", StudentProfile())
    _seed_profile_widgets(profile)
    thread_id = st.session_state.setdefault("thread_id", str(uuid4()))
    history = st.session_state.setdefault("chat_history", [])

    st.sidebar.button("Reset Session", on_click=_reset_session)
    profile = _profile_sidebar()

    for item in history:
        with st.chat_message(item["role"]):
            if item["role"] == "user":
                st.markdown(item["content"])
            else:
                _render_response(item["response"])

    prompt = st.chat_input(
        "Ask about NUST, FAST-NUCES, COMSATS, or Air University"
    )
    if prompt:
        with st.spinner("Preparing grounded guidance..."):
            try:
                # The sidebar profile is sent with every turn so manual edits reach
                # the agent; the returned profile is written back to the sidebar.
                response = run_counselor_turn(prompt, thread_id, profile=profile)
            except Exception as exc:
                st.error(f"The counselor could not complete this turn: {exc}")
                return
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "response": response})
        st.session_state["profile"] = response.updated_profile
        st.session_state["_pending_profile"] = response.updated_profile
        st.session_state["chat_history"] = history
        st.rerun()


if __name__ == "__main__":
    main()
