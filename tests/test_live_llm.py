"""Live LLM smoke test (Phases I3 and I6). Skipped unless ADMITGUIDE_LIVE_LLM=1.

Run it alone, never with the offline suite. The three bounded I6 checks:

    ADMITGUIDE_LIVE_LLM=1 pytest tests/test_live_llm.py -s -k execution_path

It contacts the one provider named by ADMITGUIDE_LIVE_PROVIDER (default Groq);
the other provider keys are blanked for this run so no other service is called.
LangSmith tracing is switched off. It needs the prospectus index and the cached
embedding model, and makes a handful of short requests.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

LIVE = os.getenv("ADMITGUIDE_LIVE_LLM") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="live LLM smoke test: set ADMITGUIDE_LIVE_LLM=1")

PROVIDER = os.getenv("ADMITGUIDE_LIVE_PROVIDER", "Groq")
_KEYS = {"Groq": "GROQ_API_KEY", "Gemini": "GEMINI_API_KEY", "OpenAI": "OPENAI_API_KEY"}

if LIVE:
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    from dotenv import load_dotenv

    load_dotenv(".env", override=False)
    for _name, _key in _KEYS.items():
        if _name != PROVIDER:
            os.environ[_key] = ""

import src.agent as agent  # noqa: E402
import tests.eval_suite as eval_suite  # noqa: E402
from src.agent import (  # noqa: E402
    FALLBACK,
    run_counselor_turn,
    run_counselor_turn_with_details,
)
from src.schemas import StudentProfile  # noqa: E402
from src.tools import calculate_merit  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _live_setup():
    if [name for name, _ in agent.LLM_PROVIDERS] != [PROVIDER]:
        pytest.skip(f"run this file alone with only {PROVIDER} configured")
    if not eval_suite.rag_index_available():
        pytest.skip("prospectus index not built")


def _ask(question: str, profile: StudentProfile | None = None):
    return run_counselor_turn(question, f"live-{uuid4().hex}", profile=profile)


@pytest.mark.parametrize("question, citation, must_contain, source", [
    # Sensitive: exact document text, no model call at all.
    ("What is the FAST-NUCES tuition fee per credit hour?", "[FAST_Fees_2026.pdf, Page 1]",
     ("2026-27", "per credit hour", "BBA / BS Rs. 12,000"), "quotes"),
    ("What are the eligibility criteria for the NUST Entry Test (NET)?",
     "[NUST_Prospectus_2025.pdf, Page 2]",
     ("ELIGIBILITY CRITERIA", "Minimum 60% aggregate marks"), "quotes"),
    # Not sensitive: the answer must be the model's own checked summary.
    ("How long does the NUST NET result remain valid, and can I take it more than once?",
     "[NUST_Prospectus_2025.pdf, Page 2]", ("admission cycle",), "summary"),
])
def test_execution_path_of_grounded_answers(question, citation, must_contain, source):
    response, details = run_counselor_turn_with_details(question, f"live-{uuid4().hex}")
    print(f"\nQ: {question}\n{response.reply_markdown}\n-- {details.answer_source}"
          f"\n-- {details.model_status}\n-- events: {details.model_events}"
          f"\n-- citations: {response.citations}")
    assert response.citations == [citation]
    assert eval_suite.citation_matches_source_document(citation)
    assert all(text in response.reply_markdown for text in must_contain)
    assert details.answer_source == agent.ANSWER_SOURCES[source]
    assert details.llm_answered is (source == "summary")
    if source == "quotes":
        assert details.model_events == ()
    else:
        assert any(e.startswith(f"summary: {PROVIDER} ok") for e in details.model_events)


def test_unsupported_question_returns_the_exact_fallback():
    response = _ask("What is the hostel curfew time at NUST?")
    assert response.reply_markdown == FALLBACK
    assert response.citations == []


def test_merit_stays_deterministic_with_a_live_model():
    profile = StudentProfile(
        matric_obtained=990, matric_total=1100, fsc_obtained=990, fsc_total=1100,
        entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
    )
    response = _ask("Calculate my NUST aggregate.", profile=profile)
    expected = calculate_merit("NUST", profile)
    assert f"{expected:.2f}%" in response.reply_markdown
    assert expected == pytest.approx(78.75)
