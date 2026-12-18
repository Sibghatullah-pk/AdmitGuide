"""Live LLM smoke test (Phase I3). Skipped unless ADMITGUIDE_LIVE_LLM=1.

Run it alone, never with the offline suite:

    ADMITGUIDE_LIVE_LLM=1 HF_HOME=D:/work/hf_cache pytest tests/test_live_llm.py -s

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
from src.agent import FALLBACK, run_counselor_turn  # noqa: E402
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


@pytest.mark.parametrize("question, prefix", [
    ("What is the FAST-NUCES tuition fee per credit hour?", "FAST_"),
    ("What are the eligibility criteria for the NUST Entry Test (NET)?", "NUST_"),
])
def test_factual_answer_is_grounded_in_verified_citations(question, prefix):
    response = _ask(question)
    print(f"\n[{agent.ACTIVE_LLM_PROVIDER}] {question}\n{response.reply_markdown}\n"
          f"citations={response.citations}")
    assert agent.ACTIVE_LLM_PROVIDER == PROVIDER
    assert response.reply_markdown != FALLBACK
    assert response.citations and all(c.startswith(f"[{prefix}") for c in response.citations)
    assert all(eval_suite.citation_matches_source_document(c) for c in response.citations)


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
