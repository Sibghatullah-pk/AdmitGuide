"""Phase I5 tests: live reliability settings, turn status, cards, synthetic demo, UI.

Offline like every unit test: model providers are fakes, and the one UI check
uses the real index and catalog without any model.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from openai import OpenAIError
from streamlit.testing.v1 import AppTest

import src.agent as agent
import tests.eval_suite as eval_suite
from src.agent import run_counselor_turn_with_details
from src.demo_ranking import SYNTHETIC_CITATION, SYNTHETIC_PROFILE, synthetic_ranking_cards
from src.presentation import UNASSESSED
from src.schemas import RetrievalResult, StudentProfile
from src.tools import calculate_merit

ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(ROOT / "src" / "app.py")
NET_PROFILE = StudentProfile(
    matric_obtained=990, matric_total=1100, fsc_obtained=990, fsc_total=1100,
    entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
    preferred_fields=["Computer Science"], max_annual_budget_pkr=500_000,
)
RULES = "[NUST_Prospectus_2026.pdf, Page 5]"
EVIDENCE = RetrievalResult(
    found=True, answer_context=f"Source: {RULES}\nApplicants must pass the NET.",
    citations=[RULES])
needs_index = pytest.mark.skipif(not eval_suite.rag_index_available(),
                                 reason="prospectus index not built")


class _FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        if isinstance(self.reply, Exception):
            raise self.reply
        return AIMessage(content=self.reply)


def _turn(message: str, profile: StudentProfile | None = None):
    return run_counselor_turn_with_details(message, f"i5-{uuid4().hex}", profile)


# --- Tracing and provider settings ---------------------------------------------------

@pytest.mark.parametrize("flag, key, expected", [
    ("", "lsv2_test", False),     # a key alone never turns tracing on
    ("1", "", False),             # the flag needs a key
    ("1", "lsv2_test", True),
    ("true", "lsv2_test", True),
])
def test_langsmith_tracing_is_opt_in(monkeypatch, flag, key, expected):
    monkeypatch.setenv("ADMITGUIDE_TRACING", flag)
    monkeypatch.setenv("LANGCHAIN_API_KEY", key)
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    assert agent.tracing_opted_in() is expected


def test_tracing_is_off_in_the_test_run():
    import os
    assert agent.TRACING_ENABLED is False
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_groq_is_the_preferred_provider_and_the_order_is_configurable(monkeypatch):
    monkeypatch.delenv("ADMITGUIDE_LLM_PROVIDERS", raising=False)
    assert agent.provider_order() == ["groq", "gemini", "openai"]
    monkeypatch.setenv("ADMITGUIDE_LLM_PROVIDERS", "openai, groq, unknown")
    assert agent.provider_order() == ["openai", "groq"]


def test_providers_are_built_in_the_configured_order(monkeypatch):
    # Building ChatOpenAI clients does not contact any service.
    monkeypatch.setenv("ADMITGUIDE_OFFLINE", "0")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.delenv("ADMITGUIDE_LLM_PROVIDERS", raising=False)
    assert [name for name, _ in agent._build_llm_providers()] == ["Groq", "Gemini", "OpenAI"]
    monkeypatch.setenv("ADMITGUIDE_LLM_PROVIDERS", "groq")
    assert [name for name, _ in agent._build_llm_providers()] == ["Groq"]


# --- Per-turn model status ---------------------------------------------------------


@pytest.mark.usefixtures("documents_only")
def test_offline_turn_reports_a_local_answer(monkeypatch):
    monkeypatch.setattr(agent, "_real_search_prospectus",
                        lambda query, university=None, coverage_query=None: EVIDENCE)
    response, details = _turn("What does NUST say about the NET?")
    assert details.model_status == "No LLM call this turn"
    assert details.answer_source == agent.ANSWER_SOURCES["quotes"]
    assert not details.llm_answered
    assert details.model_events == () and not details.local_fallback
    assert details.evidence == ((RULES, "Applicants must pass the NET."),)
    assert response.citations == [RULES]


@pytest.mark.usefixtures("documents_only")
def test_turn_reports_the_model_that_answered(monkeypatch):
    monkeypatch.setattr(agent, "_real_search_prospectus",
                        lambda query, university=None, coverage_query=None: EVIDENCE)
    monkeypatch.setattr(agent, "LLM", _FakeLLM(f"Applicants must pass the NET. {RULES}"))
    _response, details = _turn("What does NUST say about the NET?")
    assert details.model_status == "LLM calls: summary by Configured"
    assert details.answer_source == agent.ANSWER_SOURCES["summary"]
    assert details.llm_answered
    assert details.model_events == ("summary: Configured ok",)


@pytest.mark.usefixtures("documents_only")
def test_turn_reports_a_local_fallback_after_a_provider_error(monkeypatch):
    monkeypatch.setattr(agent, "_real_search_prospectus",
                        lambda query, university=None, coverage_query=None: EVIDENCE)
    monkeypatch.setattr(agent, "LLM", _FakeLLM(OpenAIError("outage")))
    response, details = _turn("What does NUST say about the NET?")
    assert details.local_fallback
    assert details.model_status == (
        "Local fallback for summary: Configured failed (OpenAIError)")
    assert details.answer_source == agent.ANSWER_SOURCES["quotes"]
    assert not details.llm_answered
    assert "Applicants must pass the NET." in response.reply_markdown


# --- Programme cards ---------------------------------------------------------------

def test_real_programme_cards_show_units_tests_eligibility_and_citations():
    response, details = _turn("Recommend programmes for me.", NET_PROFILE)
    cards = details.programme_cards
    assert cards and response.recommendations == []  # no closing merit for a NET score
    for card in cards:
        assert card.assessment == UNASSESSED
        assert card.citations
        assert all(eval_suite.citation_matches_source_document(c) for c in card.citations)
        assert not card.synthetic
    nust = next(c for c in cards if c.university == "NUST")
    assert nust.aggregate == f"{calculate_merit('NUST', NET_PROFILE):.2f}%"
    assert nust.test_compatible is True and nust.historical_closing_merit is None
    assert "publish no final closing merit" in nust.assessment_reason
    assert nust.fees[0].startswith("PKR 216,750 per semester")
    assert nust.budget_status.startswith("Unknown: the fee is stated per semester")
    assert nust.eligibility.startswith("At least 60% in both Matric and FSc.")
    fast = next(c for c in cards if c.university == "FAST-NUCES")
    assert fast.aggregate == "Not calculated" and fast.test_compatible is False
    assert "Needs a NU test score; your saved test is NET" in fast.test_compatibility
    # A published figure is shown, but a NET score is not compared with it.
    comsats = next(c for c in cards if c.university == "COMSATS" and c.campus == "Islamabad")
    assert comsats.historical_closing_merit.startswith("88.26 (Spring 2025 final closing merit)")
    air = next(c for c in cards if c.university == "Air University (AU)" and "Islamabad" in c.campus)
    assert "79.65% (Fall 2026 first merit list)" in air.historical_closing_merit
    assert "Islamabad campus" in air.fees[0]
    assert any("Campus basis (inferred)" == line.label for line in air.evidence)


def test_cards_only_on_recommendation_turns():
    thread = f"i5-{uuid4().hex}"
    _first, details = run_counselor_turn_with_details("Recommend programmes for me.", thread,
                                                      NET_PROFILE)
    _second, later = run_counselor_turn_with_details("Calculate my NUST aggregate.", thread)
    assert details.programme_cards and later.programme_cards == ()


# --- Synthetic ranking demo ---------------------------------------------------------

def test_synthetic_demo_shows_every_tier_and_is_labelled():
    cards = synthetic_ranking_cards()
    assert [c.assessment for c in cards] == ["High Chance", "Borderline", "Reach"]
    assert all(c.synthetic and c.citations == (SYNTHETIC_CITATION,) for c in cards)
    assert all("demo, not a NUST programme" in c.programme for c in cards)
    assert all(c.aggregate == f"{calculate_merit('NUST', SYNTHETIC_PROFILE):.2f}%" for c in cards)
    # Budget fit is shown on each card, from the stated annual fee and the saved budget.
    assert [c.budget_status.split(" your budget")[0] for c in cards] == ["Within", "Above", "Within"]


def test_schema_recommendation_cards_state_when_no_budget_is_saved():
    demo_card = synthetic_ranking_cards()[0]
    from src.demo_ranking import synthetic_candidates
    from src.presentation import card_from_recommendation
    card = card_from_recommendation(synthetic_candidates()[0])
    assert card.budget_status == "No budget saved."
    assert demo_card.budget_status.startswith("Within your budget of PKR 500,000")


def test_reply_is_shown_with_short_source_links_and_without_a_second_disclaimer():
    from src.app import _display_reply
    shown = _display_reply(
        "The fee is PKR 216,750.\n\nSource: [NUST_Fees_2026.pdf, Page 1]\n\n"
        "This is non-binding advisory guidance and does not guarantee admission.")
    assert shown == (
        "The fee is PKR 216,750.\n\nSource: [NUST fee page](https://nust.edu.pk/admissions/"
        "fee-structure/undergraduate-financial-matters/)")
    assert _display_reply("A plain answer.") == "A plain answer."


def test_private_use_icon_glyphs_are_not_shown_in_evidence():
    from src.app import _display_text
    assert _display_text("Home \uf105 Admissions \uf105 Fee Structure") == (
        "Home   Admissions   Fee Structure")
    assert _display_text("BBA / BS Rs. 12,000") == "BBA / BS Rs. 12,000"


def test_synthetic_data_never_reaches_real_counselling():
    assert "demo_ranking" not in (ROOT / "src" / "agent.py").read_text(encoding="utf-8")
    assert "demo_ranking" not in (ROOT / "src" / "catalog.py").read_text(encoding="utf-8")
    assert not eval_suite.citation_matches_source_document(SYNTHETIC_CITATION)
    response, details = _turn("Recommend programmes for me.", NET_PROFILE)
    text = response.reply_markdown + str(details)
    assert "SYNTHETIC" not in text and "Synthetic programme" not in text


# --- One UI integration check --------------------------------------------------------

@needs_index
@pytest.mark.parametrize("debug", [False, True])
def test_ui_answer_evidence_profile_sync_cards_and_demo(monkeypatch, debug):
    monkeypatch.setenv("ADMITGUIDE_DEBUG", "1" if debug else "")
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    assert not at.exception
    header = " ".join(md.value for md in at.markdown)
    assert ("LangSmith tracing off (opt-in)" in header) is debug
    assert ("Verified programme catalog:" in header) is debug
    assert [tab.label for tab in at.tabs] == [
        "Counsellor", "Programme options", "Ranking demo (synthetic data)"]

    # An example question: a direct sentence, a linked source and collapsed evidence.
    at.button(key="example_0").click().run()
    assert not at.exception
    answer = at.chat_message[1].markdown[0].value
    assert answer.startswith("The NUST BS Computer Science tuition fee for national students is "
                             "PKR 216,750 per semester for 2026-27. Additional charges apply")
    assert "[NUST fee page](https://nust.edu.pk/" in answer
    chat = "\n".join(md.value for message in at.chat_message for md in message.markdown)
    assert ("Final answer: verified official facts (deterministic)" in chat) is debug
    assert ("No LLM call this turn" in chat) is debug
    evidence = [e for e in at.chat_message[1].expander if e.label == "Evidence"]
    assert evidence and not evidence[0].proto.expanded

    # Marks typed in the chat reach the sidebar; options appear as structured cards on request.
    at.chat_input[0].set_value(
        "My Matric is 990/1100, FSc 990/1100, NET 150/200. "
        "Recommend computer science programmes for me.").run()
    assert not at.exception
    assert at.sidebar.number_input(key="matric_obtained").value == 990
    assert {m.label: m.value for m in at.sidebar.metric}["NUST"] == "78.75%"
    chat = "\n".join(md.value for message in at.chat_message for md in message.markdown)
    assert "PKR 216,750 tuition per semester" in chat and "Your aggregates: NUST 78.75%" in chat
    assert ">Not compared<" not in chat  # cards are closed until the student opens them
    at.toggle(key="cards_turn_3").set_value(True).run()
    assert not at.exception
    chat = "\n".join(md.value for message in at.chat_message for md in message.markdown)
    assert ">Not compared<" in chat and "Different entry test needed" in chat
    assert "SYNTHETIC" not in chat
    # One disclaimer for the page, not one per answer.
    assert "non-binding" not in chat
    assert sum("non-binding" in c.value for c in at.main.caption) == 1

    # The ranking demo is separate and labelled as synthetic.
    page = " ".join(md.value for md in at.markdown)
    assert any("SYNTHETIC DEMO DATA" in w.value for w in at.warning)
    for tier in (">High Chance<", ">Borderline<", ">Reach<"):
        assert tier in page
    # Cards are laid out row by row, so a stacked (mobile) layout keeps the ranking order.
    positions = [page.index(name) for name in (
        "Synthetic programme A", "Synthetic programme B", "Synthetic programme C")]
    assert positions == sorted(positions)
