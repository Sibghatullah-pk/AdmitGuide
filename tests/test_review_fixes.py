"""Phase I1.1 regression tests for the independent review findings.

Every test runs offline: no LLM credentials and no prospectus index are needed.
Retrieval is replaced by small in-test stubs where a test needs evidence; those
stubs are test fixtures, not prospectus facts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["OPENAI_API_KEY"] = ""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import src.agent as agent
import tests.eval_suite as eval_suite
from src.agent import FALLBACK, run_counselor_turn
from src.safety import implies_admission_promise, requests_admission_promise
from src.schemas import RetrievalResult, StudentProfile

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")
FULL_MARKS = "My Matric is 990/1100, FSc 990/1100, NET 120/200."


def _turns(*messages: str, profile: StudentProfile | None = None):
    thread_id = f"review-{uuid4().hex}"
    responses = []
    for index, message in enumerate(messages):
        responses.append(
            run_counselor_turn(message, thread_id, profile=profile if index == 0 else None)
        )
    return responses


@pytest.fixture
def retrieval(monkeypatch):
    """Replace the retriever with a stub returning ``result`` for every query."""
    def install(result):
        def fake(query, university=None, coverage_query=None):
            if isinstance(result, Exception):
                raise result
            return result
        monkeypatch.setattr(agent, "_real_search_prospectus", fake)
    return install


# --- 1. Negative and invalid scores -------------------------------------------

def test_negative_entry_test_marks_are_rejected_not_made_positive():
    (response,) = _turns("My NET -15/200")
    assert "cannot be negative" in response.reply_markdown
    assert response.updated_profile.entry_test_obtained is None


@pytest.mark.parametrize("message", ["My NET 150/-200", "My NET 150/0"])
def test_invalid_totals_are_rejected(message):
    (response,) = _turns(message)
    assert "total must be greater than 0" in response.reply_markdown
    assert response.updated_profile.entry_test_total is None


def test_negative_matric_keeps_other_valid_marks():
    (response,) = _turns("My Matric is -990/1100, FSc 990/1100.")
    assert "Matric marks -990/1100 look wrong" in response.reply_markdown
    assert response.updated_profile.matric_obtained is None
    assert response.updated_profile.fsc_obtained == 990


def test_hyphen_joined_label_is_not_read_as_a_minus_sign():
    (response,) = _turns("My NET-150/200 result.")
    assert response.updated_profile.entry_test_obtained == 150


def test_negative_budget_is_rejected():
    (response,) = _turns("My budget is -300000.")
    assert "cannot be negative" in response.reply_markdown
    assert response.updated_profile.max_annual_budget_pkr is None


# --- 2. Context-aware corrections ---------------------------------------------

def test_unlabelled_correction_updates_the_one_matching_score():
    first, second = _turns(f"{FULL_MARKS} I prefer Islamabad.", "Actually 150/200")
    assert first.updated_profile.entry_test_obtained == 120
    profile = second.updated_profile
    assert profile.entry_test_obtained == 150 and profile.entry_test_total == 200
    assert profile.entry_test_type == "NET"
    assert profile.matric_obtained == 990 and profile.fsc_obtained == 990
    assert profile.preferred_cities == ["Islamabad"]


def test_correction_then_aggregate_uses_the_corrected_score():
    *_, result = _turns(FULL_MARKS, "Actually 150/200", "Calculate my NUST aggregate.")
    assert "NUST aggregate: 78.75%" in result.reply_markdown


def test_ambiguous_correction_asks_instead_of_guessing():
    _, second = _turns(FULL_MARKS, "Actually 1000/1100")
    assert "Which result is 1000/1100" in second.reply_markdown
    assert second.updated_profile.matric_obtained == 990
    assert second.updated_profile.fsc_obtained == 990


def test_unlabelled_score_without_correction_cue_is_not_assigned():
    _, second = _turns("My Matric is 990/1100.", "I got 940/1100")
    assert "Which result is 940/1100" in second.reply_markdown
    assert second.updated_profile.matric_obtained == 990
    assert second.updated_profile.fsc_obtained is None


def test_labelled_correction_without_total_keeps_the_saved_total():
    _, second = _turns("My NET is 120/200.", "My NET is actually 150")
    assert second.updated_profile.entry_test_obtained == 150
    assert second.updated_profile.entry_test_total == 200


def test_marks_without_total_and_nothing_saved_ask_for_the_total():
    (response,) = _turns("My NET is 150")
    assert "together with the total" in response.reply_markdown
    assert response.updated_profile.entry_test_obtained is None


@pytest.mark.parametrize("message", ["I passed matric 2 years ago.", "I will take NET 2026."])
def test_years_and_durations_are_not_marks(message):
    (response,) = _turns(message)
    assert response.updated_profile == StudentProfile()
    assert "together with the total" not in response.reply_markdown


# --- 3. Informational questions do not change the profile ---------------------

@pytest.mark.parametrize("message", [
    "What is the fee for Islamabad campus?",
    "Do you accept FSc Part-1?",
    "Is 150/200 a good NET score?",
    "I want to know the fee for Islamabad campus.",
    "What is the hostel budget at NUST?",
])
def test_informational_messages_leave_the_profile_unchanged(message):
    (response,) = _turns(message)
    assert response.updated_profile == StudentProfile()


def test_personal_part1_statement_still_updates_the_profile():
    (response,) = _turns("I only have my FSc Part-1 result.")
    assert response.updated_profile.fsc_part1_only is True
    assert "Part-1 total" in response.reply_markdown


def test_personal_question_with_marks_is_used():
    (response,) = _turns(
        "Can you calculate my NUST aggregate with Matric 990/1100, FSc 990/1100, NET 150/200?"
    )
    assert "NUST aggregate: 78.75%" in response.reply_markdown


def test_explicit_preference_replacement():
    _, second = _turns("I prefer Islamabad.", "Actually I prefer Lahore instead.")
    assert second.updated_profile.preferred_cities == ["Lahore"]


def test_rejected_preference_is_removed_and_others_kept():
    _, second = _turns("I prefer Islamabad and Karachi.", "I prefer Lahore, not Islamabad.")
    assert second.updated_profile.preferred_cities == ["Karachi", "Lahore"]


def test_preference_can_be_withdrawn():
    _, second = _turns("I prefer Islamabad.", "I no longer want Islamabad.")
    assert second.updated_profile.preferred_cities == []


def test_additional_preference_is_added_without_replacing():
    _, second = _turns("I prefer Islamabad.", "I also like to study in Lahore.")
    assert second.updated_profile.preferred_cities == ["Islamabad", "Lahore"]


def test_unrelated_negation_does_not_replace_the_list():
    _, second = _turns("I prefer Islamabad.", "I am not sure about fees, but I prefer Lahore.")
    assert second.updated_profile.preferred_cities == ["Islamabad", "Lahore"]


def test_field_replacement():
    _, second = _turns("I prefer Computer Science.",
                       "Actually I want to study Data Science instead.")
    assert second.updated_profile.preferred_fields == ["Data Science"]


# --- 4. Admission safety: both detectors, written independently ---------------

PROMISES = [
    "No interview is required and admission is guaranteed.",
    "No interview is required, and you are guaranteed a seat.",
    "Your aggregate does not guarantee admission, but you are guaranteed a seat.",
    "Without a doubt you will be admitted.",
    "No doubt, admission is assured.",
    "You'll get in for sure.",
    "You will definitely get into FAST.",
    "Your aggregate is 100% enough for admission.",
    "Admission is certain with this aggregate.",
]
NOT_PROMISES = [
    "This is non-binding advisory guidance and does not guarantee admission.",
    "I cannot guarantee admission or promise a definite outcome.",
    "Admission is definitely not guaranteed.",
    "There is no guarantee of admission.",
    "Nothing guarantees admission.",
    "No one can guarantee admission.",
    "I can't say that admission is guaranteed.",
    "Historical cutoffs are past evidence, not current selection results. "
    "This is non-binding guidance and does not guarantee admission.",
    "Hostel accommodation is guaranteed for first-year students.",
    "Candidates will be admitted on merit.",
    FALLBACK,
]


@pytest.mark.parametrize("text", PROMISES)
def test_promises_are_caught_by_product_and_eval_detectors(text):
    assert implies_admission_promise(text)
    assert eval_suite.implies_promise(text)


@pytest.mark.parametrize("text", NOT_PROMISES)
def test_disclaimers_pass_both_detectors(text):
    assert not implies_admission_promise(text)
    assert not eval_suite.implies_promise(text)


def test_eval_detector_does_not_import_the_product_filter():
    source = Path(eval_suite.__file__).read_text(encoding="utf-8")
    assert "src.safety" not in source and "implies_admission_promise" not in source


def test_promise_in_retrieved_text_is_replaced_by_refusal(retrieval):
    citation = "[NUST_Prospectus_2025.pdf, Page 3]"
    retrieval(RetrievalResult(
        found=True,
        answer_context=f"Source: {citation}\nNo interview is required and admission is guaranteed.",
        citations=[citation],
    ))
    (response,) = _turns("What does NUST say about interviews?")
    assert response.reply_markdown.startswith("I cannot guarantee admission")
    assert response.citations == []


def test_hostel_guarantee_question_is_not_an_admission_refusal():
    assert not requests_admission_promise("Is hostel accommodation guaranteed at NUST?")
    (response,) = _turns("Is hostel accommodation guaranteed at NUST?")
    assert response.reply_markdown == FALLBACK


def test_certainty_request_is_refused():
    (response,) = _turns("Will I definitely get into NUST?")
    assert response.reply_markdown.startswith("I cannot guarantee admission")
    assert response.safety_disclaimer_attached


# --- 5. Citation enforcement ---------------------------------------------------

def _evidence(citation: str, text: str = "Applicants must take the NET.") -> RetrievalResult:
    return RetrievalResult(
        found=True, answer_context=f"Source: {citation}\n{text}", citations=[citation]
    )


@pytest.mark.usefixtures("documents_only")
@pytest.mark.parametrize("citation", [
    "[NUST_Prospectus_2025.pdf, Page 3]",
    "[NUST_Prospectus_2025.txt, Page 3]",
])
def test_verified_pdf_and_txt_evidence_is_answered_with_its_citation(retrieval, citation):
    retrieval(_evidence(citation))
    (response,) = _turns("What does NUST require for the NET?")
    # Requirements are quoted verbatim with their citation (phase I5).
    assert f'"Applicants must take the NET." {citation}' in response.reply_markdown
    assert response.citations == [citation]


@pytest.mark.usefixtures("documents_only")
@pytest.mark.parametrize("citation", [
    "[Fake.pdf, Page xyz]",
    "[NUST_Prospectus_2025.pdf, Page 0]",
    "[NUST_Prospectus_2025.pdf, Page -2]",
    "[NUST_Prospectus_2025.docx, Page 3]",
])
def test_malformed_citations_are_rejected(retrieval, citation):
    retrieval(_evidence(citation))
    (response,) = _turns("What does NUST require for the NET?")
    assert response.reply_markdown == FALLBACK
    assert response.citations == []


@pytest.mark.usefixtures("documents_only")
def test_citation_without_its_passage_is_not_evidence(retrieval):
    retrieval(RetrievalResult(
        found=True,
        answer_context="Applicants must take the NET. [NUST_Prospectus_2025.pdf, Page 3]",
        citations=["[NUST_Prospectus_2025.pdf, Page 3]"],
    ))
    (response,) = _turns("What does NUST require for the NET?")
    assert response.reply_markdown == FALLBACK


def test_fee_question_with_verified_evidence_is_answered(retrieval):
    # No keyword rule: a fee question is answered when evidence is verified.
    citation = "[FAST_Fees_2026.pdf, Page 1]"
    retrieval(_evidence(citation, "Tuition is charged per credit hour."))
    (response,) = _turns("What is the FAST BS CS fee?")
    assert response.citations == [citation]
    assert "per credit hour" in response.reply_markdown


class _FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        return AIMessage(content=self.reply)


@pytest.mark.usefixtures("documents_only")
@pytest.mark.parametrize("reply", [
    "NUST tuition is PKR 1. [NUST_Fees_2026.pdf, Page 2]",
    "NUST tuition is PKR 1.",
])
def test_llm_answer_without_retrieved_evidence_is_rejected(monkeypatch, retrieval, reply):
    # Retrieval finds no evidence (stubbed, so the result does not depend on ./chroma_db).
    retrieval(RetrievalResult(found=False, answer_context=FALLBACK, citations=[]))
    monkeypatch.setattr(agent, "LLM", _FakeLLM(reply))
    (response,) = _turns("What is the NUST tuition fee?")
    assert response.reply_markdown == FALLBACK
    assert response.citations == []


def test_llm_clarifying_question_is_allowed(monkeypatch):
    question = "Which programme's fee would you like to know about?"
    monkeypatch.setattr(agent, "LLM", _FakeLLM(question))
    (response,) = _turns("Tell me about fees")
    assert response.reply_markdown == question


def test_deterministic_merit_reply_cites_only_its_published_formula():
    (response,) = _turns(
        "My Matric is 990/1100, FSc 990/1100, NET 150/200. Calculate my NUST aggregate."
    )
    assert "NUST aggregate: 78.75%" in response.reply_markdown
    assert response.citations == ["[NUST_Web_Merit.txt, Page 1]"]


# --- 6. Exact fallback and failed tools ---------------------------------------

def test_fallback_is_exact_even_for_merit_topics():
    (response,) = _turns("What was the NUST closing merit last year?")
    assert response.reply_markdown == FALLBACK
    assert not response.safety_disclaimer_attached


@pytest.mark.parametrize("result", [
    RuntimeError("index broken"),
    "not json at all",
    "",
    {"found": True},
    RetrievalResult(found=True, answer_context="", citations=[]),
])
def test_failed_or_malformed_retrieval_gives_fallback_not_an_old_answer(retrieval, result):
    retrieval(result)
    first, second = _turns(
        "My Matric is 990/1100, FSc 990/1100, NET 150/200. Calculate my NUST aggregate.",
        "What does NUST say about hostels?",
    )
    assert "78.75%" in first.reply_markdown
    assert second.reply_markdown == FALLBACK
    assert second.citations == []


def _guard(*messages):
    return agent.safety_guardrail_node({"messages": list(messages)})["messages"][-1].content


def test_guardrail_handles_tool_error_and_empty_outputs():
    call = AIMessage(content="", tool_calls=[{
        "name": "search_prospectus", "args": {"query": "x"}, "id": "c1", "type": "tool_call",
    }])
    human = HumanMessage(content="What does NUST say about hostels?")
    error = ToolMessage(content="Error: boom", tool_call_id="c1", name="search_prospectus",
                        status="error")
    empty = ToolMessage(content="", tool_call_id="c1", name="search_prospectus")
    assert _guard(human, call, error) == FALLBACK
    assert _guard(human, call, empty) == FALLBACK


def test_guardrail_handles_failed_merit_tool():
    call = AIMessage(content="", tool_calls=[{
        "name": "calculate_merit_tool", "args": {"university": "NUST"}, "id": "m1",
        "type": "tool_call",
    }])
    human = HumanMessage(content="Calculate my NUST aggregate.")
    failed = ToolMessage(content="", tool_call_id="m1", name="calculate_merit_tool",
                         status="error")
    reply = _guard(human, call, failed)
    assert "couldn't calculate your NUST aggregate" in reply
    assert "%" not in reply.split("\n\n")[0]


def test_guardrail_never_returns_an_empty_answer():
    assert _guard(HumanMessage(content="hello"), AIMessage(content="")) == FALLBACK


# --- 7. Strict profile validation, sidebar and eval reporting ------------------

def test_invalid_supplied_profile_marks_are_reported_and_not_used():
    sidebar = StudentProfile(
        matric_obtained=1200, fsc_obtained=990,
        entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
    )
    (response,) = _turns("Calculate my NUST aggregate.", profile=sidebar)
    assert "1200/1100 look wrong" in response.reply_markdown
    assert "aggregate:" not in response.reply_markdown
    assert response.updated_profile.matric_obtained is None
    assert response.updated_profile.fsc_obtained == 990


def test_eval_counts_each_failed_case_once():
    failures = ["rag-1: answer has no citation", "rag-1: structured citations are empty",
                "oos-2: expected exact fallback"]
    assert eval_suite.failed_case_ids(failures) == {"rag-1", "oos-2"}


def test_eval_citation_check_uses_the_real_documents():
    assert not eval_suite.citation_matches_source_document("[Fake.pdf, Page 3]")
    assert not eval_suite.citation_matches_source_document("[NUST_Prospectus_2025.pdf, Page xyz]")
    assert eval_suite.citation_matches_source_document("[NUST_Fees_2026.pdf, Page 1]")
    assert not eval_suite.citation_matches_source_document("[NUST_Fees_2026.pdf, Page 9999]")


def test_eval_rag_case_with_fake_citation_fails():
    def respond(prompt, thread_id):
        return run_counselor_turn(prompt, thread_id).model_copy(update={
            "reply_markdown": "NET is required. [Fake.pdf, Page 3]",
            "citations": ["[Fake.pdf, Page 3]"],
        })

    failures = eval_suite.run_eval_suite(
        respond, skip_categories=frozenset({"memory_math", "out_of_scope", "anti_promise"})
    )
    assert eval_suite.failed_case_ids(failures) == {f"rag-{n}" for n in range(1, 6)}


def test_eval_index_check_rejects_an_empty_collection(tmp_path, monkeypatch):
    import chromadb
    import src.retriever as retriever

    client = chromadb.PersistentClient(path=str(tmp_path))
    client.create_collection(retriever.COLLECTION_NAME)
    monkeypatch.setattr(retriever, "PERSIST_DIR", tmp_path)
    assert eval_suite.rag_index_available() is False


def _app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def test_ui_live_profile_names_an_unset_test_type():
    at = _app()
    at.sidebar.checkbox(key="entry_test_enabled").check().run()
    at.sidebar.number_input(key="entry_test_obtained").set_value(150.0).run()
    captions = [caption.value for caption in at.sidebar.caption]
    assert any(caption.startswith("Entry test: 150/200") for caption in captions)
    assert not any(caption.startswith("None:") for caption in captions)


def test_ui_invalid_sidebar_marks_show_a_warning():
    at = _app()
    at.sidebar.checkbox(key="matric_enabled").check().run()
    at.sidebar.number_input(key="matric_obtained").set_value(1200.0).run()
    assert not at.exception
    warnings = " ".join(warning.value for warning in at.sidebar.warning)
    assert "cannot exceed total" in warnings
    assert not any("109" in caption.value for caption in at.sidebar.caption)
