
"""Closed-world semantic retrieval from the local prospectus database."""

from pathlib import Path
import re
from typing import Optional

import chromadb

from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.schemas import RetrievalResult


EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "admitguide_prospectus"
PERSIST_DIR = Path("chroma_db")

SIMILARITY_THRESHOLD = 0.72
TOP_K = 5

FALLBACK = "Not found in prospectus."
GENERIC_QUERY_TERMS = {
    "admission",
    "admissions",
    "aggregate",
    "annual",
    "applicant",
    "application",
    "apply",
    "campus",
    "college",
    "computer",
    "criteria",
    "degree",
    "eligible",
    "eligibility",
    "entry",
    "explain",
    "fee",
    "fees",
    "help",
    "include",
    "matric",
    "merit",
    "please",
    "programme",
    "program",
    "prospectus",
    "provide",
    "selection",
    "show",
    "tell",
    "university",
    "tuition",
    "describe",
    "answer",
    "what",
    "which",
}

UNIVERSITY_ALIASES = {
    "nust": "NUST",
    "fast": "FAST-NUCES",
    "fast-nuces": "FAST-NUCES",
    "fast_nuces": "FAST-NUCES",
    "comsats": "COMSATS",
    "au": "Air University",
    "air university": "Air University",
    "air university islamabad": "Air University",
    "air-university": "Air University",
}


def normalize_university(university: str) -> Optional[str]:
    """Convert university aliases into canonical names."""
    return UNIVERSITY_ALIASES.get(university.strip().lower())


def _context_covers_query(query: str, context: str) -> bool:
    """Reject retrieved passages that omit the query's specific subject terms."""
    required_terms = {
        term.lower()
        for term in re.findall(r"\b[a-zA-Z]{6,}\b", query)
        if term.lower() not in GENERIC_QUERY_TERMS
    }
    lowered_context = context.lower()
    return all(term in lowered_context for term in required_terms)


def search_prospectus(
    query: str,
    university: Optional[str] = None,
) -> RetrievalResult:
    """Return cited prospectus context or the exact closed-world fallback."""

    if not query or not query.strip():
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    if university:
        university_name = normalize_university(university)

        if university_name is None:
            return RetrievalResult(
                found=False,
                answer_context=FALLBACK,
                citations=[],
            )
    else:
        university_name = None

    if not PERSIST_DIR.exists():
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    client = chromadb.PersistentClient(
        path=str(PERSIST_DIR)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )
    except Exception:
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    if collection.count() == 0:
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    embedding_model = HuggingFaceEmbedding(
        model_name=EMBED_MODEL,
        device="cpu",
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model,
    )

    filters = None

    if university_name:
        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="university",
                    value=university_name,
                    operator=FilterOperator.EQ,
                )
            ]
        )

    retriever = index.as_retriever(
        similarity_top_k=TOP_K,
        filters=filters,
    )

    results = retriever.retrieve(query.strip())

    relevant_context = []
    citations = []

    for result in results:
        score = result.score

        if score is None or score < SIMILARITY_THRESHOLD:
            continue

        metadata = result.node.metadata

        source_file = metadata.get("source_file")
        page_label = metadata.get("page_label")

        if not source_file or not page_label:
            continue

        citation = f"[{source_file}, Page {page_label}]"

        relevant_context.append(
            f"Source: {citation}\n"
            f"{result.node.get_content()}"
        )

        if citation not in citations:
            citations.append(citation)

    if not relevant_context:
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    answer_context = "\n\n".join(relevant_context)
    if not _context_covers_query(query, answer_context):
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    return RetrievalResult(
        found=True,
        answer_context=answer_context,
        citations=citations,
    )
