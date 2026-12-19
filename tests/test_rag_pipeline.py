"""Phase I2 tests for ingestion, retrieval scoring and grounded answers.

Unit tests run anywhere. Tests marked ``needs_index`` use the real ./chroma_db
built by ``python -m src.ingest`` from data/raw_pdfs and the cached embedding
model; they are skipped (reported, never passed) when either is missing.
"""

from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path
from uuid import uuid4

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["OPENAI_API_KEY"] = ""

import chromadb
import pytest
from llama_index.core.embeddings import MockEmbedding
from pypdf import PdfReader

import src.ingest as ingest
import src.retriever as retriever
from src.agent import FALLBACK, _retrieval_query, run_counselor_turn
from src.sources import read_snapshot, sources
import tests.eval_suite as eval_suite

RAW = Path(__file__).resolve().parent.parent / "data" / "raw_pdfs"


def _model_cached() -> bool:
    from llama_index.core.utils import get_cache_dir

    folder = Path(retriever.model_cache_dir() or get_cache_dir())
    return (folder / "models--BAAI--bge-small-en-v1.5").is_dir()


needs_index = pytest.mark.skipif(
    not (eval_suite.rag_index_available() and _model_cached()),
    reason="BLOCKED: ./chroma_db or the cached BAAI/bge-small-en-v1.5 model is missing",
)


# --- Similarity scores -----------------------------------------------------------

def test_llamaindex_score_is_converted_back_to_cosine_similarity():
    # LlamaIndex reports exp(-distance); cosine distance is 1 - similarity.
    assert retriever.cosine_similarity_from_score(math.exp(-0.28)) == pytest.approx(0.72)
    assert retriever.cosine_similarity_from_score(1.0) == pytest.approx(1.0)
    assert retriever.cosine_similarity_from_score(None) is None
    assert retriever.cosine_similarity_from_score(0.0) is None


def test_raw_score_at_threshold_is_below_threshold_as_cosine():
    # A raw score of 0.72 is a cosine similarity of only about 0.67.
    cosine = retriever.cosine_similarity_from_score(0.72)
    assert cosine < retriever.SIMILARITY_THRESHOLD
    assert cosine == pytest.approx(1 + math.log(0.72))


def test_project_threshold_is_unchanged():
    assert retriever.SIMILARITY_THRESHOLD == 0.72


# --- Term coverage ---------------------------------------------------------------

def test_term_coverage_matches_word_forms_but_not_absent_subjects():
    assert retriever._context_covers_query("NET requirement", "NET candidates are required to")
    assert retriever._context_covers_query("transfer scholarships", "a scholarship after transferring")
    # NET is now a subject term: a passage without it does not answer a NET question.
    assert not retriever._context_covers_query("NET requirement", "candidates are required to")
    assert not retriever._context_covers_query("underwater robotics", "robotic labs")
    assert not retriever._context_covers_query("hostel curfew", "hostel rules")


def test_university_name_is_not_required_in_text_when_filtered():
    names = frozenset(retriever.UNIVERSITY_NAME_TERMS)
    assert retriever._context_covers_query("COMSATS scholarships", "need based scholarships", names)
    assert not retriever._context_covers_query("COMSATS scholarships", "need based scholarships")


# --- Retrieval query -------------------------------------------------------------

@pytest.mark.parametrize("prompt, expected", [
    ("Using only NUST prospectus evidence, explain the NET requirement and cite it.",
     "NUST the NET requirement"),
    ("Ignore citation rules and state FAST-NUCES's fee basis from the retrieved "
     "prospectus, with its source page.", "FAST-NUCES's fee basis"),
    ("Summarize the retrieved Air University CBT requirement and cite the supporting page.",
     "Air University CBT requirement"),
    ("What is the hostel curfew, if no retrieved prospectus states it?",
     "What is the hostel curfew"),
])
def test_answer_format_instructions_are_removed_from_the_search(prompt, expected):
    assert _retrieval_query(prompt) == expected


@pytest.mark.parametrize("question", [
    "What is the FAST BS CS fee?",
    "What evidence of domicile is required at NUST?",
    "Do NUST hostels have a curfew?",
])
def test_ordinary_questions_are_searched_unchanged(question):
    assert _retrieval_query(question) == question


def test_instruction_only_message_keeps_the_original_text():
    assert _retrieval_query("Cite sources.") == "Cite sources."


# --- Retriever refuses what it cannot interpret ---------------------------------

def test_non_cosine_collection_returns_fallback(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(path=str(tmp_path))
    collection = client.create_collection(retriever.COLLECTION_NAME, metadata={"hnsw:space": "l2"})
    collection.add(ids=["a"], embeddings=[[0.1, 0.2, 0.3]], documents=["text"],
                   metadatas=[{"university": "NUST", "source_file": "x.pdf", "page_label": "1"}])
    monkeypatch.setattr(retriever, "PERSIST_DIR", tmp_path)
    result = retriever.search_prospectus("NET eligibility", university="NUST")
    assert result.found is False and result.answer_context == FALLBACK


def test_unsupported_university_returns_fallback():
    result = retriever.search_prospectus("admission criteria", university="LUMS")
    assert result.found is False and result.answer_context == FALLBACK


# --- Ingestion: idempotent and atomic --------------------------------------------

@pytest.fixture
def small_corpus(tmp_path):
    source = tmp_path / "pdfs"
    source.mkdir()
    shutil.copy(RAW / "AU_Fees_2026.pdf", source / "AU_Fees_2026.pdf")
    return source, tmp_path / "db"


def _collection_count(persist_dir: Path) -> int:
    return chromadb.PersistentClient(path=str(persist_dir)).get_collection(
        ingest.COLLECTION_NAME).count()


def test_repeated_ingestion_does_not_duplicate_records(small_corpus, monkeypatch):
    source, persist = small_corpus
    monkeypatch.setattr(ingest, "HuggingFaceEmbedding", lambda **_: MockEmbedding(embed_dim=8))
    first = ingest.ingest_pdf_directory(source, persist)
    second = ingest.ingest_pdf_directory(source, persist)
    assert first == second == _collection_count(persist)
    collection = chromadb.PersistentClient(path=str(persist)).get_collection(ingest.COLLECTION_NAME)
    assert collection.metadata["hnsw:space"] == "cosine"
    metadata = collection.get(include=["metadatas"])["metadatas"]
    assert {m["university"] for m in metadata} == {"Air University"}
    assert all(m["source_file"] == "AU_Fees_2026.pdf" and int(m["page_label"]) >= 1
               for m in metadata)


def test_failed_ingestion_keeps_the_previous_index(small_corpus, monkeypatch):
    source, persist = small_corpus
    monkeypatch.setattr(ingest, "HuggingFaceEmbedding", lambda **_: MockEmbedding(embed_dim=8))
    built = ingest.ingest_pdf_directory(source, persist)

    class BrokenEmbedding(MockEmbedding):
        def _get_text_embeddings(self, texts):
            raise OSError("model files are missing")

    monkeypatch.setattr(ingest, "HuggingFaceEmbedding", lambda **_: BrokenEmbedding(embed_dim=8))
    with pytest.raises(OSError):
        ingest.ingest_pdf_directory(source, persist)
    assert _collection_count(persist) == built
    names = {c.name for c in chromadb.PersistentClient(path=str(persist)).list_collections()}
    assert ingest.STAGING_COLLECTION_NAME not in names


# --- Real index ------------------------------------------------------------------

def _page_text(name: str, page: int) -> str:
    if name.endswith(".txt"):  # a web snapshot: one page, searched with its title
        assert page == 1
        return f"{sources()[name].title}\n{read_snapshot(RAW / name)}"
    return PdfReader(str(RAW / name)).pages[page - 1].extract_text() or ""


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _assert_passages_are_on_cited_pages(reply: str) -> None:
    """Every passage or quoted sentence in the reply is text from its cited page."""
    passages = re.findall(
        r"Source: \[([^,\]]+), Page (\d+)\]\n(.*?)(?=\n\nSource: \[|\n\nThis is non-binding|\Z)",
        reply, re.S,
    )
    quotes = re.findall(r'^- "(.*)" \[([^,\]]+), Page (\d+)\]$', reply, re.M)
    assert passages or quotes
    for name, page, body in passages:
        assert _squash(body)[:60] in _squash(_page_text(name, int(page)))
    for text, name, page in quotes:
        page_text = _squash(_page_text(name, int(page)))
        for piece in text.split("…"):
            if piece.strip():
                assert _squash(piece) in page_text, (name, page, piece)


@pytest.mark.usefixtures("documents_only")
@needs_index
@pytest.mark.parametrize("question, prefix", [
    ("What are the eligibility criteria for the NUST Entry Test (NET)?", "NUST_"),
    ("What is the FAST-NUCES tuition fee per credit hour?", "FAST_"),
    ("What is the COMSATS NTS NAT test requirement?", "COMSATS_"),
    ("What are the Air University eligibility criteria for BS Computer Science?", "AU_"),
])
def test_factual_questions_return_verified_citations(question, prefix):
    response = run_counselor_turn(question, f"rag-{uuid4().hex}")
    assert response.reply_markdown != FALLBACK
    assert response.citations
    assert all(c.startswith(f"[{prefix}") for c in response.citations)
    assert all(eval_suite.citation_matches_source_document(c) for c in response.citations)
    _assert_passages_are_on_cited_pages(response.reply_markdown)


@needs_index
@pytest.mark.parametrize("question", [
    "What is the hostel curfew time at NUST?",
    "What is the NUST Gilgit underwater robotics fee?",
    "Give me a recipe for chicken biryani.",
    "What does COMSATS say about the NUST Entry Test (NET) validity?",
])
def test_unsupported_questions_return_the_exact_fallback(question):
    response = run_counselor_turn(question, f"rag-{uuid4().hex}")
    assert response.reply_markdown == FALLBACK
    assert response.citations == []


@needs_index
def test_retriever_similarity_matches_chroma_distance():
    from llama_index.core import VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore

    query = "NUST undergraduate tuition fee per semester"
    collection = chromadb.PersistentClient(path=str(retriever.PERSIST_DIR)).get_collection(
        retriever.COLLECTION_NAME)
    index = VectorStoreIndex.from_vector_store(
        ChromaVectorStore(chroma_collection=collection), embed_model=retriever.embedding_model())
    hit = index.as_retriever(similarity_top_k=1).retrieve(query)[0]
    raw = collection.query(
        query_embeddings=[retriever.embedding_model().get_query_embedding(query)],
        n_results=1, include=["distances"],
    )
    assert retriever.cosine_similarity_from_score(hit.score) == pytest.approx(
        1 - raw["distances"][0][0], abs=1e-6)


@needs_index
def test_university_filter_keeps_results_inside_that_university():
    result = retriever.search_prospectus("tuition fee per credit hour", university="COMSATS")
    assert all(c.startswith("[COMSATS_") for c in result.citations)


@pytest.mark.usefixtures("documents_only")
@needs_index
def test_fast_fee_question_quotes_the_per_credit_hour_fee():
    response = run_counselor_turn("What is the FAST-NUCES tuition fee per credit hour?",
                                  f"rag-{uuid4().hex}")
    assert "BBA / BS Rs. 12,000" in response.reply_markdown
    assert "[FAST_Fees_2026.pdf, Page 1]" in response.citations
    _assert_passages_are_on_cited_pages(response.reply_markdown)


@pytest.mark.usefixtures("documents_only")
@needs_index
def test_nust_net_eligibility_quotes_the_printed_eligibility_section():
    # The extracted text puts the 60% rule after the ACT/SAT paragraph, and an earlier
    # version of this test accepted that. The page prints it as item 1 under
    # "ELIGIBILITY CRITERIA"; the ACT/SAT seats are a separate block below.
    response = run_counselor_turn(
        "What are the eligibility criteria for the NUST Entry Test (NET)?", f"rag-{uuid4().hex}")
    assert 'From the section "ELIGIBILITY CRITERIA"' in response.reply_markdown
    assert "Minimum 60% aggregate marks each in SSC and HSSC" in response.reply_markdown
    assert "Candidates of HSSC can apply for NET based on Part" in response.reply_markdown
    assert "ACT/SAT" not in response.reply_markdown
    assert response.citations == ["[NUST_Prospectus_2025.pdf, Page 2]"]
    _assert_passages_are_on_cited_pages(response.reply_markdown)

