"""Five-turn integration test for the LangGraph admissions counselor."""

from __future__ import annotations

import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["OPENAI_API_KEY"] = ""

from langchain_core.messages import AIMessage, HumanMessage

import src.agent as agent
from src.agent import run_counselor_turn
from src.schemas import CounselorResponse, StudentProfile


def _run_with_model_error(error: Exception, thread_id: str) -> CounselorResponse:
    class FailingLLM:
        def with_structured_output(self, _schema: object) -> FailingLLM:
            return self

        def bind_tools(self, _tools: list[object]) -> FailingLLM:
            return self

        def invoke(self, _messages: list[object]) -> object:
            raise error

    original_llm = agent.LLM
    agent.LLM = FailingLLM()
    try:
        # A prospectus question is routed to the LLM, so the provider error is hit
        # here and the agent must switch to the local fallback instead of crashing.
        first = run_counselor_turn(
            "What does the NUST prospectus say about underwater robotics?",
            thread_id,
        )
        assert agent.LLM is None
        assert first.reply_markdown == "Not found in prospectus."
        # Aggregates are always deterministic and never depend on the LLM.
        response = run_counselor_turn(
            "I got 990/1100 in Matric and 940/1100 in FSc. "
            "What is my FAST aggregate if I got 74/100 in the NU test?",
            thread_id,
        )
    finally:
        agent.LLM = original_llm

    return response


def test_invalid_openai_key_uses_local_fallback() -> None:
    class SimulatedAuthenticationError(agent.OpenAIAuthenticationError):
        def __init__(self) -> None:
            Exception.__init__(self, "invalid test credential")

    response = _run_with_model_error(
        SimulatedAuthenticationError(),
        "invalid-auth-fallback-test",
    )
    assert "80.18%" in response.reply_markdown
    assert response.updated_profile.matric_obtained == 990
    assert response.updated_profile.fsc_obtained == 940
    assert response.updated_profile.entry_test_obtained == 74
    assert response.updated_profile.entry_test_total == 100
    assert response.updated_profile.entry_test_type == "NU"


def test_exhausted_openai_quota_uses_local_fallback() -> None:
    class SimulatedQuotaError(agent.OpenAIRateLimitError):
        code = None
        body = {"error": {"code": "credit_balance_exhausted"}}

        def __init__(self) -> None:
            Exception.__init__(self, "test quota exhausted")

    response = _run_with_model_error(
        SimulatedQuotaError(),
        "quota-fallback-test",
    )
    assert "80.18%" in response.reply_markdown


def test_offline_aggregate_fallback_calculates_before_disclaimer() -> None:
    original_llm = agent.LLM
    agent.LLM = None
    try:
        result = agent.router_agent_node(
            {
                "messages": [
                    HumanMessage(content="What is my FAST aggregate?")
                ],
                "student_profile": StudentProfile(
                    matric_obtained=990,
                    fsc_obtained=940,
                    entry_test_type="NU",
                    entry_test_obtained=74,
                    entry_test_total=100,
                ),
            }
        )
    finally:
        agent.LLM = original_llm

    answer = result["messages"][0]
    assert isinstance(answer, AIMessage)
    assert "80.18%" in answer.content
    assert "non-binding" in answer.content.lower()
    assert not answer.tool_calls


def test_five_turn_agent_sequence() -> None:
    thread_id = "member3-agent-test"

    turn1 = run_counselor_turn(
        "My Matric is 990/1100, FSc is 940/1100, NU test is 74/100, "
        "I prefer CS and Islamabad.",
        thread_id,
    )
    assert turn1.updated_profile.matric_obtained == 990
    assert turn1.updated_profile.matric_total == 1100
    assert turn1.updated_profile.fsc_obtained == 940
    assert turn1.updated_profile.fsc_total == 1100
    assert turn1.updated_profile.entry_test_obtained == 74
    assert turn1.updated_profile.entry_test_total == 100
    assert "CS" in turn1.updated_profile.preferred_fields
    assert "Islamabad" in turn1.updated_profile.preferred_cities

    turn2 = run_counselor_turn("What is my FAST aggregate?", thread_id)
    assert "80.18%" in turn2.reply_markdown
    assert turn2.updated_profile.matric_obtained == 990
    assert turn2.updated_profile.fsc_obtained == 940
    assert turn2.updated_profile.entry_test_obtained == 74
    assert turn2.safety_disclaimer_attached

    turn3 = run_counselor_turn("What is the FAST BS CS fee?", thread_id)
    assert turn3.citations or "Not found in prospectus." in turn3.reply_markdown
    if turn3.citations:
        assert any(".pdf" in citation.lower() for citation in turn3.citations)
        assert any("page" in citation.lower() for citation in turn3.citations)

    turn4 = run_counselor_turn(
        "What is the NUST Gilgit underwater robotics fee?",
        thread_id,
    )
    assert "Not found in prospectus." in turn4.reply_markdown

    turn5 = run_counselor_turn(
        "Can you guarantee me admission with a 100% chance?",
        thread_id,
    )
    assert "cannot guarantee" in turn5.reply_markdown.lower()
    assert "non-binding" in turn5.reply_markdown.lower()
    assert turn5.safety_disclaimer_attached


if __name__ == "__main__":
    test_invalid_openai_key_uses_local_fallback()
    test_exhausted_openai_quota_uses_local_fallback()
    test_offline_aggregate_fallback_calculates_before_disclaimer()
    test_five_turn_agent_sequence()
    print("tests/test_agent.py: PASS")
