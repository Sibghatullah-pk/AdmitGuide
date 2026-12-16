"""Streamlit interface for the AdmitGuide counselor."""

from __future__ import annotations

from html import escape
import os
import re
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from src.schemas import CounselorResponse, ProgramRecommendation, StudentProfile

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
_POSITIVE_ADMISSION_PROMISE = re.compile(
    r"\b(?:you\b.{0,40}\b(?:are|will be)\s+(?:guaranteed|assured|certain)"
    r"|(?:admission|acceptance)\s+(?:is\s+)?(?:guaranteed|certain|assured)"
    r"|(?:guarantee|promise)\b.{0,70}\b(?:admission|acceptance|a place)\b"
    r"|(?:definitely|certainly)\b.{0,70}\b(?:be admitted|accepted|admission)\b)",
    re.IGNORECASE | re.DOTALL,
)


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
    if updated_profile.matric_obtained is not None:
        sidebar.caption(
            f"Matric: {updated_profile.matric_obtained:g}/"
            f"{updated_profile.matric_total:g} "
            f"({updated_profile.matric_obtained / updated_profile.matric_total:.1%})"
        )
    if updated_profile.fsc_obtained is not None:
        sidebar.caption(
            f"FSc: {updated_profile.fsc_obtained:g}/{updated_profile.fsc_total:g} "
            f"({updated_profile.fsc_obtained / updated_profile.fsc_total:.1%})"
        )
    if updated_profile.entry_test_obtained is not None:
        sidebar.caption(
            f"{updated_profile.entry_test_type}: "
            f"{updated_profile.entry_test_obtained:g}/"
            f"{updated_profile.entry_test_total:g}"
        )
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

    try:
        from src.tools import calculate_merit
    except ImportError as exc:
        sidebar.error(f"Merit calculator could not be loaded: {exc}")
        return

    for university, required_test in UNIVERSITIES:
        if profile.entry_test_type != required_test:
            sidebar.metric(university, "—")
            sidebar.caption(f"Select the {required_test} result for this preview.")
            continue
        try:
            aggregate = calculate_merit(university, profile)
        except NotImplementedError:
            sidebar.metric(university, "Unavailable")
            sidebar.caption("The deterministic merit calculator is not implemented.")
            continue
        sidebar.metric(university, f"{aggregate:.2f}%")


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
          <div>Estimated annual fee: {annual_fee}</div>
          <p>{escape(recommendation.reasoning)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Evidence: {recommendation.citation}")


def _render_response(response: CounselorResponse) -> None:
    reply = response.reply_markdown
    lowered_reply = reply.lower()
    if _POSITIVE_ADMISSION_PROMISE.search(reply):
        reply = (
            "I can't guarantee or promise admission. University decisions are "
            "independent, and this guidance is non-binding."
        )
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


@st.cache_resource(show_spinner=False)
def _get_agent():
    from src.agent import build_graph

    return build_graph()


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
                agent = _get_agent()
            except ImportError as exc:
                st.error(f"The counselor agent could not be loaded: {exc}")
                return
            result = agent.invoke(
                {"user_message": prompt, "profile": profile},
                config={"configurable": {"thread_id": thread_id}},
            )
        response_data = result.get("response")
        if response_data is None:
            raise RuntimeError("The counselor agent returned no structured response.")
        response = (
            response_data
            if isinstance(response_data, CounselorResponse)
            else CounselorResponse.model_validate(response_data)
        )
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "response": response})
        st.session_state["profile"] = response.updated_profile
        st.session_state["_pending_profile"] = response.updated_profile
        st.session_state["chat_history"] = history
        st.rerun()


if __name__ == "__main__":
    main()
