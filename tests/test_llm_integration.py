"""Phase I3 regression tests: grounded LLM synthesis, offline isolation and retrieval fixes.

Every test runs offline. Model providers are replaced by small fakes and retrieval
by in-test stubs; the passages below are test fixtures, not prospectus facts.
"""

from __future__ import annotations

import math
import os
import socket
from types import SimpleNamespace
from uuid import uuid4

import chromadb
import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from llama_index.core.schema import NodeWithScore, TextNode
from openai import OpenAIError

import src.agent as agent
import src.ingest as ingest
import src.retriever as retriever
from src.agent import FALLBACK, run_counselor_turn
from src.safety import ADMISSION_REFUSAL
from src.schemas import RetrievalResult, StudentProfile
from src.tools import calculate_merit

FEES = "[NUST_Fees_2026.pdf, Page 2]"
RULES = "[NUST_Prospectus_2026.pdf, Page 5]"
PASSAGES = (
    f"Source: {FEES}\nTuition fee is PKR 171,350 per semester.\n\n"
    f"Source: {RULES}\nApplicants must pass the NET with at least 60% marks."
)
EVIDENCE = [FEES, RULES]
# Fee, eligibility and merit summaries end with the exact source line (phase I4).
FEE_CONTEXT = (
    f'\n\nSource excerpts (exact wording):\n- "Tuition fee is PKR 171,350 per semester." {FEES}'
)
SAVED = StudentProfile(
    matric_obtained=990, matric_total=1100, fsc_obtained=990, fsc_total=1100,
    entry_test_type="NET", entry_test_obtained=120, entry_test_total=200,
)


@pytest.fixture
def retrieval(monkeypatch):
    def install(result):
        monkeypatch.setattr(agent, "_real_search_prospectus", lambda query, university=None: result)
    return install


class _FakeLLM:
    """Returns one fixed message for every call (router and summary alike)."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema):
        return self

    def invoke(self, _messages):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply if isinstance(self.reply, AIMessage) else AIMessage(content=self.reply)


def _ask(question: str, profile: StudentProfile | None = None):
    return run_counselor_turn(question, f"i3-{uuid4().hex}", profile=profile)


# --- 1. Offline isolation --------------------------------------------------------

def test_unit_tests_run_with_every_provider_disabled(monkeypatch):
    assert agent.llm_disabled()
    assert agent.LLM is None and agent.LLM_PROVIDERS == []
    monkeypatch.setenv("GROQ_API_KEY", "gsk_not_a_real_key")
    assert agent._build_llm_providers() == []


def test_dotenv_does_not_override_explicit_settings(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_from_dotenv\nADMITGUIDE_OFFLINE=0\n", encoding="utf-8")
    monkeypatch.setenv("GROQ_API_KEY", "")
    load_dotenv(env_file, override=False)
    assert os.environ["GROQ_API_KEY"] == ""
    assert os.environ["ADMITGUIDE_OFFLINE"] == "1"


def test_network_connections_are_blocked_during_unit_tests():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(RuntimeError, match="must not open network connections"):
            sock.connect(("203.0.113.1", 443))  # TEST-NET-3, never routed


# --- 2. Retrieval: short domain terms and irrelevant passages ---------------------

@pytest.mark.parametrize("query, passage, expected", [
    ("What is the AU CBT schedule?", "Eligibility: at least 60% marks in FSc.", False),
    ("What is the AU CBT schedule?", "The Computer Based Test is held in July.", True),
    ("What is the NUST fee?", "Calculus 3 credit hours, Physics 3 credit hours.", False),
    ("What is the NUST fee?", "Tuition fee per semester is listed below.", True),
    ("BS CS seats", "BS Electrical Engineering has 120 seats.", False),
    ("BS CS seats", "BS Computer Science has 120 seats.", True),
    ("NET syllabus", "The net amount payable is shown.", False),
    ("NET syllabus", "NUST Entry Test covers mathematics.", True),
    ("NTS test", "Scores from the National Testing Service are accepted.", True),
    ("BS programmes", "Programmes offered this year.", True),  # BS is not a subject
])
def test_each_passage_must_name_the_short_subject_terms(query, passage, expected):
    assert retriever._passage_about_subject(query, passage) is expected


class _FakeCollection:
    metadata = {"hnsw:space": "cosine"}

    def count(self):
        return 3


def _node(text: str, cosine: float, page: str) -> NodeWithScore:
    node = TextNode(text=text, metadata={"source_file": "AU_Fees_2026.pdf", "page_label": page})
    return NodeWithScore(node=node, score=math.exp(cosine - 1))  # Chroma store: exp(-distance)


def _stub_index(monkeypatch, tmp_path, nodes):
    monkeypatch.setattr(retriever, "PERSIST_DIR", tmp_path)
    monkeypatch.setattr(retriever.chromadb, "PersistentClient",
                        lambda path: SimpleNamespace(get_collection=lambda name: _FakeCollection()))
    monkeypatch.setattr(retriever, "ChromaVectorStore", lambda chroma_collection: None)
    monkeypatch.setattr(retriever, "embedding_model", lambda: None)
    index = SimpleNamespace(as_retriever=lambda **kw: SimpleNamespace(retrieve=lambda q: nodes))
    monkeypatch.setattr(retriever, "VectorStoreIndex",
                        SimpleNamespace(from_vector_store=lambda **kw: index))


def test_irrelevant_passages_above_threshold_are_dropped(monkeypatch, tmp_path):
    _stub_index(monkeypatch, tmp_path, [
        _node("Course table: Calculus, Physics, Programming.", 0.80, "11"),
        _node("Tuition fee is charged per credit hour.", 0.76, "1"),
        _node("Hostel fee is listed separately.", 0.70, "2"),  # below 0.72
    ])
    result = retriever.search_prospectus("What is the Air University tuition fee?", "AU")
    assert result.found
    assert result.citations == ["[AU_Fees_2026.pdf, Page 1]"]
    assert "Course table" not in result.answer_context


def test_question_with_no_passage_naming_its_subject_gets_the_fallback(monkeypatch, tmp_path):
    _stub_index(monkeypatch, tmp_path, [
        _node("Eligibility: at least 50% marks in FSc.", 0.79, "3"),
    ])
    result = retriever.search_prospectus("What is the Air University CBT pattern?", "AU")
    assert result == RetrievalResult(found=False, answer_context=FALLBACK, citations=[])


@pytest.mark.parametrize("score", [
    None, float("nan"), float("inf"), float("-inf"), 0.0, -0.5, math.e, 2.0,
])
def test_non_finite_or_impossible_scores_are_rejected(score):
    assert retriever.cosine_similarity_from_score(score) is None


def test_valid_score_converts_to_cosine():
    assert retriever.cosine_similarity_from_score(math.exp(-0.25)) == pytest.approx(0.75)


# --- 3. Ingestion keeps the previous index when the swap fails --------------------

def _collection(client, name, count):
    collection = client.create_collection(name=name, metadata={"hnsw:space": "cosine"})
    collection.add(ids=[f"{name}-{i}" for i in range(count)],
                   embeddings=[[float(i), 1.0] for i in range(count)],
                   documents=[f"chunk {i}" for i in range(count)])
    return collection


def test_failed_rename_keeps_the_previous_index_live(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(path=str(tmp_path))
    _collection(client, ingest.COLLECTION_NAME, 3)
    staging = _collection(client, ingest.STAGING_COLLECTION_NAME, 5)

    real_modify = type(staging).modify

    def failing_modify(self, name=None, **kwargs):
        if self.name == ingest.STAGING_COLLECTION_NAME and name == ingest.COLLECTION_NAME:
            raise RuntimeError("simulated rename failure")
        return real_modify(self, name=name, **kwargs)

    monkeypatch.setattr(type(staging), "modify", failing_modify)
    with pytest.raises(RuntimeError, match="simulated rename failure"):
        ingest._swap_in_staging(client, staging)

    names = {c.name for c in client.list_collections()}
    assert ingest.COLLECTION_NAME in names
    assert client.get_collection(ingest.COLLECTION_NAME).count() == 3
    assert ingest.STAGING_COLLECTION_NAME not in names
    assert ingest.BACKUP_COLLECTION_NAME not in names


def test_successful_swap_replaces_the_index_and_removes_the_backup(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    _collection(client, ingest.COLLECTION_NAME, 3)
    staging = _collection(client, ingest.STAGING_COLLECTION_NAME, 5)
    ingest._swap_in_staging(client, staging)
    names = {c.name for c in client.list_collections()}
    assert names == {ingest.COLLECTION_NAME}
    assert client.get_collection(ingest.COLLECTION_NAME).count() == 5


# --- 4. Tools always see the validated saved profile ------------------------------

def test_llm_supplied_profile_is_replaced_by_the_saved_profile():
    invented = {**SAVED.model_dump(), "entry_test_obtained": 199}
    response = AIMessage(content="", tool_calls=[{
        "name": "calculate_merit_tool", "id": "m1", "type": "tool_call",
        "args": {"university": "NUST", "profile": invented},
    }])
    fixed = agent._with_saved_profile(response, SAVED)
    assert fixed.tool_calls[0]["args"]["profile"] == SAVED.model_dump()
    assert fixed.tool_calls[0]["args"]["university"] == "NUST"


def test_llm_tool_call_computes_merit_from_the_saved_profile(monkeypatch):
    invented = {**SAVED.model_dump(), "entry_test_obtained": 199}
    monkeypatch.setattr(agent, "LLM", _FakeLLM(AIMessage(content="", tool_calls=[{
        "name": "calculate_merit_tool", "id": "m1", "type": "tool_call",
        "args": {"university": "NUST", "profile": invented},
    }])))
    response = _ask("How do I stand at NUST?", profile=SAVED)
    expected = calculate_merit("NUST", SAVED)
    assert response.reply_markdown.startswith(f"NUST aggregate: {expected:.2f}%")
    assert response.updated_profile.entry_test_obtained == 120


# --- 5. Summary validation ----------------------------------------------------------

@pytest.mark.parametrize("summary", [
    f"Tuition is PKR 171,350 per semester. {FEES}",
    f"Tuition is PKR 171350 per semester {FEES}.",
    f"Tuition is PKR 171,350 per semester. {FEES} Applicants need 60% marks in the NET. {RULES}",
])
def test_grounded_summary_is_accepted(summary):
    checked = agent._validated_summary(summary, PASSAGES, EVIDENCE)
    assert checked is not None
    assert checked[0] == summary
    assert set(checked[1]) <= set(EVIDENCE) and checked[1]


@pytest.mark.parametrize("summary", [
    f"Tuition is PKR 1 per semester. {FEES}",                        # invented amount
    f"Tuition is USD 171,350 per semester. {FEES}",                  # wrong currency
    f"Tuition is PKR 171,350 per semester. {RULES}",                 # fact from another page
    f"Applicants need 65% marks in the NET. {RULES}",                # invented percentage
    "Tuition is PKR 171,350 per semester.",                          # no citation
    f"Tuition is PKR 171,350. {FEES} Hostels cost extra for every student.",  # uncited claim
    f"Tuition is PKR 171,350. [FAST_Fees_2026.pdf, Page 1]",         # citation not retrieved
    f"Tuition is PKR 171,350. [NUST_Fees_2026.pdf, Page 9]",         # page not retrieved
])
def test_ungrounded_summary_is_rejected(summary):
    assert agent._validated_summary(summary, PASSAGES, EVIDENCE) is None


@pytest.mark.parametrize("summary", ["Not found in prospectus.", "Not found in prospectus"])
def test_model_reporting_no_answer_gives_the_exact_fallback(summary):
    assert agent._validated_summary(summary, PASSAGES, EVIDENCE) == (FALLBACK, [])


# --- 6. Synthesis inside the graph --------------------------------------------------

def _evidence() -> RetrievalResult:
    return RetrievalResult(found=True, answer_context=PASSAGES, citations=EVIDENCE)


def test_valid_llm_summary_becomes_the_answer(monkeypatch, retrieval):
    retrieval(_evidence())
    summary = f"NUST tuition is PKR 171,350 per semester. {FEES}"
    monkeypatch.setattr(agent, "LLM", _FakeLLM(summary))
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown == summary + FEE_CONTEXT
    assert response.citations == [FEES]


def test_full_width_citation_brackets_are_normalised(monkeypatch, retrieval):
    # Seen live with Groq openai/gpt-oss-120b: 【file, Page N】 and non-breaking characters.
    retrieval(_evidence())
    raw = "NUST tuition is PKR\u00a0171,350 per semester\u3010NUST_Fees_2026.pdf, Page 2\u3011"
    monkeypatch.setattr(agent, "LLM", _FakeLLM(raw))
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown == f"NUST tuition is PKR 171,350 per semester{FEES}" + FEE_CONTEXT
    assert response.citations == [FEES]


def test_invalid_llm_summary_falls_back_to_the_extractive_passages(monkeypatch, retrieval):
    retrieval(_evidence())
    monkeypatch.setattr(agent, "LLM", _FakeLLM(f"NUST tuition is PKR 99,000. {FEES}"))
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown.startswith(f"Source: {FEES}")
    assert "99,000" not in response.reply_markdown
    assert response.citations == EVIDENCE


def test_summary_that_promises_admission_is_refused(monkeypatch, retrieval):
    retrieval(_evidence())
    monkeypatch.setattr(agent, "LLM", _FakeLLM(
        f"Pass the NET with 60% marks and you are guaranteed admission. {RULES}"))
    response = _ask("What marks do I need in the NET?")
    assert response.reply_markdown.startswith(ADMISSION_REFUSAL.split(".")[0])
    assert response.citations == []


def test_model_no_answer_returns_the_exact_fallback(monkeypatch, retrieval):
    retrieval(_evidence())
    monkeypatch.setattr(agent, "LLM", _FakeLLM("Not found in prospectus."))
    response = _ask("What is the NUST hostel curfew?")
    assert response.reply_markdown == FALLBACK
    assert response.citations == []


def test_without_evidence_the_summary_model_is_not_called(monkeypatch, retrieval):
    retrieval(RetrievalResult(found=False, answer_context=FALLBACK, citations=[]))
    fake = _FakeLLM(f"NUST tuition is PKR 171,350. {FEES}")
    monkeypatch.setattr(agent, "LLM", fake)
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown == FALLBACK
    assert fake.calls == 1  # the router only; the summary node never ran


def test_provider_failure_during_summary_keeps_the_extractive_answer(monkeypatch, retrieval):
    retrieval(_evidence())

    class _RouterThenFail(_FakeLLM):
        def invoke(self, messages):
            self.calls += 1
            if self.calls > 1:
                raise OpenAIError("simulated provider outage")
            return AIMessage(content="Searching.")

    model = _RouterThenFail("")
    monkeypatch.setattr(agent, "LLM", model)
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown.startswith(f"Source: {FEES}")
    # A temporary failure answers this turn locally; the model stays on for later turns.
    assert agent.LLM is model


def test_transient_router_failure_does_not_switch_the_model_off(monkeypatch, retrieval):
    retrieval(_evidence())
    summary = f"NUST tuition is PKR 171,350 per semester. {FEES}"

    class _FailOnce(_FakeLLM):
        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise _ProviderError(429, "rate_limit_exceeded")
            return AIMessage(content=summary)

    model = _FailOnce("")
    monkeypatch.setattr(agent, "LLM", model)
    first = _ask("What is the NUST tuition fee?")
    assert first.reply_markdown == summary + FEE_CONTEXT  # router fell back; summary ran
    assert agent.LLM is model


def test_permanent_provider_failure_switches_the_model_off(monkeypatch, retrieval):
    retrieval(_evidence())
    monkeypatch.setattr(agent, "LLM", _FakeLLM(_ProviderError(401)))
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown.startswith(f"Source: {FEES}")
    assert agent.LLM is None  # monkeypatch restores it after the test


def test_offline_answer_is_extractive_when_no_llm_is_configured(retrieval):
    retrieval(_evidence())
    response = _ask("What is the NUST tuition fee?")
    assert response.reply_markdown.startswith(f"Source: {FEES}")
    assert response.citations == EVIDENCE


def test_summary_node_ignores_failed_or_foreign_tool_output(monkeypatch):
    monkeypatch.setattr(agent, "LLM", _FakeLLM("unused"))
    human = HumanMessage(content="What is the NUST fee?")
    error = ToolMessage(content="Error: boom", tool_call_id="c1", name="search_prospectus",
                        status="error")
    merit = ToolMessage(content="78.75", tool_call_id="c2", name="calculate_merit_tool")
    assert agent.grounded_summary_node({"messages": [human, error]}) == {}
    assert agent.grounded_summary_node({"messages": [human, merit]}) == {}


# --- 7. Provider fallback ------------------------------------------------------------

class _ProviderError(OpenAIError):
    def __init__(self, status_code: int, body: str = ""):
        super().__init__(f"status {status_code}")
        self.status_code = status_code
        self.body = body


class _Provider:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0

    def invoke(self, _inputs):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return AIMessage(content=self.outcome)


def _configure(monkeypatch, *providers):
    named = [(f"P{i}", p) for i, p in enumerate(providers)]
    monkeypatch.setattr(agent, "LLM_PROVIDERS", named)
    monkeypatch.setattr(agent, "LLM", providers[0])
    monkeypatch.setattr(agent, "_INITIAL_LLM", providers[0])
    monkeypatch.setattr(agent, "_UNUSABLE_PROVIDERS", set())


@pytest.mark.parametrize("error", [
    _ProviderError(401), _ProviderError(403), _ProviderError(404),
    _ProviderError(429, "insufficient_quota"), _ProviderError(429, "credit_balance_exhausted"),
])
def test_permanently_failing_provider_is_skipped_after_one_try(monkeypatch, error):
    bad, good = _Provider(error), _Provider("ok")
    _configure(monkeypatch, bad, good)
    for _ in range(2):
        assert agent._invoke_with_provider_fallback(lambda p: p, []).content == "ok"
    assert bad.calls == 1 and good.calls == 2


def test_rate_limit_without_quota_message_is_retried(monkeypatch):
    flaky, good = _Provider(_ProviderError(429, "rate limit reached")), _Provider("ok")
    _configure(monkeypatch, flaky, good)
    for _ in range(2):
        agent._invoke_with_provider_fallback(lambda p: p, [])
    assert flaky.calls == 2


def test_all_unusable_providers_raise_so_the_caller_goes_offline(monkeypatch):
    first, second = _Provider(_ProviderError(403)), _Provider(_ProviderError(404))
    _configure(monkeypatch, first, second)
    with pytest.raises(OpenAIError):
        agent._invoke_with_provider_fallback(lambda p: p, [])
    with pytest.raises(agent.ProvidersUnusableError):
        agent._invoke_with_provider_fallback(lambda p: p, [])
    assert first.calls == 1 and second.calls == 1


def test_context_excerpt_keeps_the_line_that_gives_the_figure_its_meaning():
    # Real NUST_Prospectus_2025.pdf p2 wording: the 60% rule belongs to ACT/SAT seats.
    # A live summary once presented it as general NET eligibility (phase I3 finding).
    citation = "[NUST_Prospectus_2025.pdf, Page 2]"
    passages = (
        f"Source: {citation}\n"
        "this option and compete for ACT/SAT seats by taking ACT/SAT Test and\n"
        "submitting the following scores:-\n"
        "Minimum 60% aggregate marks each in SSC and HSSC OR equivalent exams."
    )
    summary = f"Candidates need at least 60% aggregate marks in SSC and HSSC. {citation}"
    assert agent._validated_summary(summary, passages, [citation]) is not None
    excerpts = agent._context_excerpts(summary, passages)
    assert excerpts == [
        '"this option and compete for ACT/SAT seats by taking ACT/SAT Test and submitting the '
        'following scores:- Minimum 60% aggregate marks each in SSC and HSSC OR equivalent '
        f'exams." {citation}'
    ]


def test_context_excerpts_are_added_only_for_fee_eligibility_and_merit_topics(
        monkeypatch, retrieval):
    retrieval(_evidence())
    summary = f"Applicants must pass the NET. {RULES}"
    monkeypatch.setattr(agent, "LLM", _FakeLLM(summary))
    plain = _ask("What does NUST say about the NET?")
    assert plain.reply_markdown == summary
    eligibility = _ask("What are the NUST eligibility criteria?")
    assert eligibility.reply_markdown.startswith(summary + "\n\nSource excerpts (exact wording):")
