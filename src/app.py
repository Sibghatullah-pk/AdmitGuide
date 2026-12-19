"""Streamlit interface for the AdmitGuide counselor (phases I5 and I8).

Answers show short source links; complete quotations sit in a collapsed Evidence
section. Model and routing diagnostics appear only with ADMITGUIDE_DEBUG=1.
"""

from __future__ import annotations

from html import escape
import os
import re
import sys
import unicodedata
from uuid import uuid4
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.agent import (  # noqa: E402
    TRACING_ENABLED,
    TurnDetails,
    build_programme_options,
    model_readiness,
    run_counselor_turn_with_details,
)
from src.catalog import verified_catalog  # noqa: E402
from src.demo_ranking import (  # noqa: E402
    SYNTHETIC_LABEL,
    SYNTHETIC_PROFILE,
    synthetic_ranking_cards,
)
from src.presentation import (  # noqa: E402
    UNASSESSED,
    ProgrammeCard,
    card_from_recommendation,
)
from src.safety import ADMISSION_REFUSAL, implies_admission_promise  # noqa: E402
from src.schemas import CounselorResponse, StudentProfile  # noqa: E402
from src.sources import describe_source, link_citations, source_link  # noqa: E402
from src.tools import MeritValidationError, calculate_merit, calculate_percentage  # noqa: E402

UNIVERSITIES = (
    ("NUST", "NET"),
    ("FAST-NUCES", "NU"),
    ("COMSATS", "NTS_NAT"),
    ("Air University", "AU_CBT"),
)
ENTRY_TESTS = ("NET", "NU", "NTS_NAT", "AU_CBT")
ADVISORY_DISCLAIMER = (
    "AdmitGuide gives non-binding guidance from official documents and does not guarantee "
    "admission. Confirm requirements with the university before you apply."
)
CARDS_SHOWN = 6
_UI_REFUSAL = f"{ADMISSION_REFUSAL} This guidance is non-binding."
EXAMPLE_QUESTIONS = (
    "What is the NUST BS Computer Science tuition fee?",
    "Which computing programmes does FAST offer in Islamabad?",
    "What is the last date to apply to COMSATS?",
    "How is merit calculated at Air University?",
    "Can I apply to FAST with 55% in FSc?",
    "Recommend computer science programmes in Islamabad.",
)
_ASSESSMENT_CLASS = {
    UNASSESSED: "ag-unassessed",
    "High Chance": "ag-high",
    "Borderline": "ag-border",
    "Reach": "ag-reach",
    "Ineligible": "ag-unassessed",
}
_STYLE = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.ag-subtitle {color:#4b5563; margin-top:-0.6rem; margin-bottom:0.6rem;}
.ag-pill {display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.78rem;
          font-weight:600; margin:0 6px 6px 0; border:1px solid transparent;}
.ag-unassessed {background:#eef1f5; color:#334155; border-color:#d5dbe3;}
.ag-high {background:#e7f6ec; color:#166534; border-color:#b7e1c4;}
.ag-border {background:#fff4d6; color:#854d0e; border-color:#f3d98b;}
.ag-reach {background:#fde8e7; color:#991b1b; border-color:#f3b8b4;}
.ag-synthetic {background:#f3e8ff; color:#6b21a8; border-color:#dcc3f5;}
.ag-ok {background:#e7f6ec; color:#166534;}
.ag-warn {background:#fff4d6; color:#854d0e;}
.ag-muted {background:#f1f5f9; color:#475569;}
.ag-card-title {font-size:1.05rem; font-weight:700; margin:0.2rem 0 0.1rem 0;}
.ag-card-sub {color:#4b5563; font-size:0.88rem; margin-bottom:0.4rem;}
.ag-grid {display:grid; grid-template-columns: minmax(120px, 170px) 1fr; gap:4px 12px;
          font-size:0.9rem;}
.ag-grid .k {color:#6b7280;}
.ag-status {color:#6b7280; font-size:0.8rem;}
@media (max-width: 640px) { .ag-grid {grid-template-columns: 1fr;} }
</style>
"""


def _debug() -> bool:
    """ADMITGUIDE_DEBUG=1 shows model status, tracing and answer-source labels."""
    return os.getenv("ADMITGUIDE_DEBUG", "").strip().lower() in {"1", "true", "yes"}


def _safe_reply(reply: str) -> str:
    """Replace a reply that promises admission; keep negated disclaimers intact.

    "This guidance does not guarantee admission" is allowed, while
    "You are guaranteed admission" is replaced.
    """
    return _UI_REFUSAL if implies_admission_promise(reply) else reply


# --- Sidebar: student profile ---------------------------------------------------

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
    sidebar.header("Student profile")
    sidebar.caption("Edits here are used on your next question. Facts you type in the "
                    "chat are saved back here.")

    with sidebar.expander("Academic marks", expanded=True):
        matric_enabled = st.checkbox("Matric marks available", key="matric_enabled")
        matric_obtained = None
        if matric_enabled:
            matric_obtained = st.number_input(
                "Matric marks obtained", min_value=0.0, step=1.0, key="matric_obtained")
        matric_total = st.number_input(
            "Matric total marks", min_value=1.0, step=1.0, key="matric_total")
        fsc_enabled = st.checkbox("FSc marks available", key="fsc_enabled")
        fsc_obtained = None
        if fsc_enabled:
            fsc_obtained = st.number_input(
                "FSc marks obtained", min_value=0.0, step=1.0, key="fsc_obtained")
        fsc_total = st.number_input("FSc total marks", min_value=1.0, step=1.0, key="fsc_total")
        fsc_part1_only = st.checkbox("FSc Part-I result only", key="fsc_part1_only")

    with sidebar.expander("Entry test", expanded=True):
        selected_test = st.selectbox(
            "Entry-test type", ("Not set", *ENTRY_TESTS), key="entry_test_type",
            help="NET: NUST, NU: FAST-NUCES, NTS_NAT: COMSATS, AU_CBT: Air University "
                 "(the test each merit formula uses).")
        entry_test_enabled = st.checkbox("Entry-test marks available", key="entry_test_enabled")
        entry_test_obtained = None
        entry_test_total = None
        if entry_test_enabled:
            entry_test_obtained = st.number_input(
                "Entry-test marks obtained", min_value=0.0, step=1.0, key="entry_test_obtained")
            entry_test_total = st.number_input(
                "Entry-test total marks", min_value=1.0, step=1.0, key="entry_test_total")

    with sidebar.expander("Preferences and budget", expanded=False):
        preferred_fields = st.text_input("Preferred fields (comma-separated)",
                                         key="preferred_fields")
        preferred_cities = st.text_input("Preferred cities (comma-separated)",
                                         key="preferred_cities")
        budget_enabled = st.checkbox("Annual budget available", key="budget_enabled")
        annual_budget = None
        if budget_enabled:
            annual_budget = st.number_input(
                "Maximum annual budget (PKR)", min_value=0, step=10000, key="annual_budget")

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

    sidebar.subheader("Live profile")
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
        sidebar.caption(f"Annual budget: PKR {updated_profile.max_annual_budget_pkr:,}")

    _render_aggregate_previews(updated_profile)
    sidebar.divider()
    sidebar.button("Reset session", on_click=_reset_session, width="stretch")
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


PREVIEW_PROGRAMME = "BS Computer Science"


def _preview_merit(university: str, profile: StudentProfile) -> float:
    """FAST and Air University weigh engineering differently; previews are for computing."""
    return calculate_merit(university, profile, PREVIEW_PROGRAMME)


def _aggregate_previews(profile: StudentProfile) -> list[tuple[str, str, str]]:
    """(university, value, note) for each university, without inventing values."""
    previews = []
    for university, required_test in UNIVERSITIES:
        if profile.matric_obtained is None or profile.fsc_obtained is None:
            previews.append((university, "—", "Enter Matric and FSc marks to preview aggregates."))
            continue
        if profile.entry_test_obtained is None or profile.entry_test_total is None:
            previews.append((university, "—",
                             "Enter the relevant entry-test marks to preview aggregates."))
            continue
        if profile.entry_test_type != required_test:
            previews.append((university, "—", f"Select the {required_test} result for this preview."))
            continue
        try:
            previews.append((university, f"{_preview_merit(university, profile):.2f}%", ""))
        except MeritValidationError as exc:
            # Invalid or ambiguous marks: explain instead of crashing the page,
            # and never show an invented value.
            previews.append((university, "—", _friendly_preview_error(str(exc))))
    return previews


def _render_aggregate_previews(profile: StudentProfile) -> None:
    sidebar = st.sidebar
    sidebar.subheader("Aggregate previews")
    sidebar.caption("For BS computing programmes.")
    previews = _aggregate_previews(profile)
    columns = sidebar.columns(2)
    for index, (university, value, _note) in enumerate(previews):
        columns[index % 2].metric(university, value)
    for note in dict.fromkeys(note for _, _, note in previews if note):
        sidebar.caption(note)


def _friendly_preview_error(message: str) -> str:
    message = message.replace("the student's", "your")
    if "Part-1 total is missing or ambiguous" in message:
        return (
            "Enter your FSc Part-1 total (for example 550) to preview this "
            "aggregate; 1100 is the full-FSc total."
        )
    return f"Check your marks: {message}"


# --- Programme cards -------------------------------------------------------------

_CITATION_IN_TEXT_RE = re.compile(r"\s*\[[^\[\]]+, Page \d+\]")


def _pill(text: str, css: str) -> str:
    return f'<span class="ag-pill {css}">{escape(text)}</span>'


def _render_programme_card(card: ProgrammeCard) -> None:
    with st.container(border=True):
        pills = _pill(card.assessment, _ASSESSMENT_CLASS.get(card.assessment, "ag-unassessed"))
        if card.synthetic:
            pills += _pill("Synthetic demo data", "ag-synthetic")
        if card.test_compatible is True:
            pills += _pill("Entry test compatible", "ag-ok")
        elif card.test_compatible is False:
            pills += _pill("Different entry test needed", "ag-warn")
        else:
            pills += _pill("Entry test not entered", "ag-muted")
        if card.location_note:
            pills += _pill(card.location_note, "ag-warn" if card.location_note.startswith(
                "Alternative") else "ag-ok")
        rows = [
            ("Aggregate", f"{card.aggregate}" + (
                f" · {card.aggregate_note}" if card.aggregate_note and card.test_compatible else "")),
            ("Entry test", card.test_compatibility),
            ("Fee", "<br>".join(escape(fee) for fee in card.fees)),
            ("Eligibility", card.eligibility),
            ("Budget", "" if card.budget_status == "No budget saved." else card.budget_status),
            ("Past closing merit", _CITATION_IN_TEXT_RE.sub("", card.historical_closing_merit or "")
             or "Not published in the documents"),
            ("Assessment", _CITATION_IN_TEXT_RE.sub("", card.assessment_reason)
             if card.assessment != UNASSESSED or card.historical_closing_merit else ""),
        ]
        grid = "".join(
            f'<div class="k">{escape(key)}</div><div>{value if key == "Fee" else escape(value)}</div>'
            for key, value in rows if value
        )
        st.markdown(
            f"{pills}"
            f'<div class="ag-card-title">{escape(card.programme)}</div>'
            f'<div class="ag-card-sub">{escape(card.university)} · {escape(card.campus)}</div>'
            f'<div class="ag-grid">{grid}</div>',
            unsafe_allow_html=True,
        )
        if card.evidence or card.notes:
            with st.expander("Evidence"):
                _render_quotes([(line.citation, f"{line.label}: {line.text}")
                                for line in card.evidence])
                for note in card.notes:
                    st.caption(f"Note: {note}")
        st.caption("Sources: " + ", ".join(source_link(c) for c in card.citations))


def _display_text(text: str) -> str:
    """Show private-use icon-font characters from web-page PDFs as spaces (display only)."""
    return "".join(" " if unicodedata.category(c) == "Co" else c for c in text)


def _render_quotes(pairs: list[tuple[str, str]]) -> None:
    """Complete quotations with the source, its edition and when it was collected."""
    by_citation: dict[str, list[str]] = {}
    for citation, text in pairs:
        by_citation.setdefault(citation, []).append(text)
    for citation, texts in by_citation.items():
        st.markdown(source_link(citation))
        st.caption(describe_source(citation))
        for text in texts:
            st.text(_display_text(text[:2500]))


def _render_card_list(cards: list[ProgrammeCard], key: str) -> None:
    """The first cards, with the rest behind a button-like toggle."""
    shown = cards
    if len(cards) > CARDS_SHOWN and not st.toggle(f"Show all {len(cards)} programmes", key=key):
        shown = cards[:CARDS_SHOWN]
    _render_cards(shown)


def _render_cards(cards: list[ProgrammeCard]) -> None:
    # One row per pair, so stacked columns on a narrow screen keep the ranking order.
    for start in range(0, len(cards), 2):
        columns = st.columns(2)
        for column, card in zip(columns, cards[start:start + 2]):
            with column:
                _render_programme_card(card)


# --- Chat rendering --------------------------------------------------------------

def _display_reply(reply: str) -> str:
    """The reply as a student sees it: linked sources, and one disclaimer (the footer)."""
    reply = re.sub(r"\n\nThis is non-binding advisory guidance and does not guarantee "
                   r"admission\.$", "", reply.strip())
    return link_citations(reply)


def _render_response(
    response: CounselorResponse, details: TurnDetails | None = None, key: str = "latest"
) -> None:
    st.markdown(_display_reply(_safe_reply(response.reply_markdown)))
    cards = list(details.programme_cards) if details is not None else []
    if not cards and response.recommendations:
        budget = response.updated_profile.max_annual_budget_pkr
        cards = [card_from_recommendation(rec, budget=budget) for rec in response.recommendations]
    if details is not None and details.help_text:
        st.caption(details.help_text)
    if details is not None and _debug():
        # Two separate facts: who wrote the answer, and what the model was called for.
        st.markdown(
            _pill(details.answer_source, "ag-ok" if details.llm_answered else "ag-muted")
            + _pill(details.model_status, "ag-warn" if details.local_fallback else "ag-muted"),
            unsafe_allow_html=True,
        )
    if cards:
        # A toggle, because each card has its own collapsed Evidence section.
        label = f"Show details and evidence for {len(cards)} programme"
        if st.toggle(label + ("" if len(cards) == 1 else "s"), key=f"cards_{key}"):
            _render_card_list(cards, key=f"all_{key}")
    elif details is not None and details.evidence:
        with st.expander("Evidence"):
            _render_quotes(list(details.evidence))
    elif response.citations:
        with st.expander("Evidence"):
            for citation in response.citations:
                st.markdown(f"- {source_link(citation)}")


def _reset_session() -> None:
    st.session_state.clear()


def _queue(question: str) -> None:
    st.session_state["queued_prompt"] = question


def _render_header(profile: StudentProfile) -> None:
    st.title("AdmitGuide")
    st.markdown(
        '<div class="ag-subtitle">Admissions counselling for NUST, FAST-NUCES, COMSATS and '
        "Air University, from their official documents.</div>",
        unsafe_allow_html=True,
    )
    if _debug():
        _render_diagnostics()
    if profile.matric_obtained is not None or profile.fsc_obtained is not None:
        columns = st.columns(4)
        for column, (university, value, note) in zip(columns, _aggregate_previews(profile)):
            column.metric(f"{university} aggregate", value,
                          help=note or f"Published merit weights for {PREVIEW_PROGRAMME}.")


def _render_diagnostics() -> None:
    tracing = ("LangSmith tracing on (inputs and outputs hidden)" if TRACING_ENABLED
               else "LangSmith tracing off (opt-in)")
    st.markdown(
        _pill(f"Model: {model_readiness()}", "ag-muted")
        + _pill(tracing, "ag-muted")
        + _pill(f"Verified programme catalog: {len(verified_catalog())} entries", "ag-muted"),
        unsafe_allow_html=True,
    )


def _counsellor_tab(history: list[dict]) -> None:
    if not history:
        st.markdown("**Try a question**")
        columns = st.columns(2)
        for index, question in enumerate(EXAMPLE_QUESTIONS):
            columns[index % 2].button(question, key=f"example_{index}", on_click=_queue,
                                      args=(question,), width="stretch")
    for index, item in enumerate(history):
        with st.chat_message(item["role"]):
            if item["role"] == "user":
                st.markdown(item["content"])
            else:
                _render_response(item["response"], item.get("details"), key=f"turn_{index}")


def _options_tab(profile: StudentProfile) -> None:
    st.markdown("Undergraduate programmes found in the official documents. Published closing merits "
                "are shown as past information. None states enough to compare with your aggregate, "
                "so no chance tier is given.")
    choice = st.selectbox("University", ("All", "NUST", "FAST-NUCES", "COMSATS", "Air University"),
                          key="options_university")
    text = "" if choice == "All" else choice
    _reply, _ranked, _citations, cards = build_programme_options(text, profile)
    if not cards:
        st.info(_reply)
        return
    st.caption(f"{len(cards)} option(s). Field preferences filter the list; city and budget "
               "only change the order.")
    _render_card_list(cards, key="options_all")


def _demo_tab() -> None:
    st.warning(SYNTHETIC_LABEL)
    st.markdown(
        "This tab only shows how the ranking rules work. Programmes, cutoffs, fees and the citation below are "
        "invented and are never used in counselling. Tiers compare an aggregate with a "
        "closing merit using a provisional ±2 point margin; they are not admission "
        "probabilities."
    )
    st.caption(
        f"Synthetic student: Matric {SYNTHETIC_PROFILE.matric_obtained:g}/"
        f"{SYNTHETIC_PROFILE.matric_total:g}, FSc {SYNTHETIC_PROFILE.fsc_obtained:g}/"
        f"{SYNTHETIC_PROFILE.fsc_total:g}, NET {SYNTHETIC_PROFILE.entry_test_obtained:g}/"
        f"{SYNTHETIC_PROFILE.entry_test_total:g}, budget PKR "
        f"{SYNTHETIC_PROFILE.max_annual_budget_pkr:,}."
    )
    _render_cards(synthetic_ranking_cards())


def main() -> None:
    st.set_page_config(page_title="AdmitGuide", page_icon=":material/school:", layout="wide")
    st.markdown(_STYLE, unsafe_allow_html=True)

    if "_pending_profile" in st.session_state:
        pending_profile = st.session_state.pop("_pending_profile")
        _seed_profile_widgets(pending_profile, overwrite=True)
    profile = st.session_state.get("profile", StudentProfile())
    _seed_profile_widgets(profile)
    thread_id = st.session_state.setdefault("thread_id", str(uuid4()))
    history = st.session_state.setdefault("chat_history", [])

    profile = _profile_sidebar()
    _render_header(profile)

    counsellor, options, demo = st.tabs(
        ["Counsellor", "Programme options", "Ranking demo (synthetic data)"])
    with counsellor:
        _counsellor_tab(history)
    with options:
        _options_tab(profile)
    with demo:
        _demo_tab()

    st.caption(ADVISORY_DISCLAIMER)
    prompt = st.chat_input("Ask about NUST, FAST-NUCES, COMSATS or Air University")
    prompt = prompt or st.session_state.pop("queued_prompt", None)
    if prompt:
        with counsellor:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching the documents and checking the evidence..."):
                    try:
                        # The sidebar profile is sent with every turn so manual edits reach
                        # the agent; the returned profile is written back to the sidebar.
                        response, details = run_counselor_turn_with_details(
                            prompt, thread_id, profile=profile)
                    except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
                        st.error(
                            "The counsellor could not complete this turn "
                            f"({type(exc).__name__}). Your profile is unchanged; please try again."
                        )
                        return
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "response": response, "details": details})
        st.session_state["profile"] = response.updated_profile
        st.session_state["_pending_profile"] = response.updated_profile
        st.session_state["chat_history"] = history
        st.rerun()


if __name__ == "__main__":
    main()
