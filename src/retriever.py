
"""Closed-world semantic retrieval from the local prospectus database."""

from functools import lru_cache
import math
import os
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

# Minimum cosine similarity between the query and a passage (project grounding law).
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


def model_cache_dir() -> Optional[str]:
    """Embedding-model cache: HF_HUB_CACHE, else HF_HOME/hub, else LlamaIndex's default.

    LlamaIndex ignores HF_HOME unless the folder is passed explicitly, which would
    put a second copy of the model in its own cache on the system drive.
    """
    if os.getenv("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    if os.getenv("HF_HOME"):
        return str(Path(os.environ["HF_HOME"]) / "hub")
    return None


@lru_cache(maxsize=1)
def embedding_model() -> HuggingFaceEmbedding:
    """Load the local embedding model once per process."""
    return HuggingFaceEmbedding(
        model_name=EMBED_MODEL,
        device="cpu",
        cache_folder=model_cache_dir(),
    )


def cosine_similarity_from_score(score: Optional[float]) -> Optional[float]:
    """Convert LlamaIndex's Chroma score back to cosine similarity.

    LlamaIndex reports ``exp(-distance)`` for Chroma results, and a cosine-space
    collection stores ``distance = 1 - cosine_similarity``. So the cosine
    similarity is ``1 + ln(score)``. Comparing the raw score with 0.72 would
    accept passages down to a cosine similarity of about 0.67.
    """
    if score is None or score <= 0:
        return None
    return 1.0 + math.log(score)


def normalize_university(university: str) -> Optional[str]:
    """Convert university aliases into canonical names."""
    return UNIVERSITY_ALIASES.get(university.strip().lower())


# Words of the university names. When a university filter is applied the
# metadata already guarantees the university, and many chunks never repeat its
# name (most COMSATS chunks do not contain "COMSATS").
UNIVERSITY_NAME_TERMS = {
    word for alias in UNIVERSITY_ALIASES for word in re.findall(r"[a-z]+", alias)
}


def _context_covers_query(
    query: str, context: str, ignored_terms: frozenset[str] = frozenset()
) -> bool:
    """Reject retrieved passages that omit the query's specific subject terms.

    Terms are compared by a light stem, so "requirement" matches "required" and
    "robotics" matches "robotic", while an absent subject ("underwater") still fails.
    """
    required_terms = {
        _stem(term.lower())
        for term in re.findall(r"\b[a-zA-Z]{6,}\b", query)
        if term.lower() not in GENERIC_QUERY_TERMS and term.lower() not in ignored_terms
    }
    lowered_context = context.lower()
    return all(term in lowered_context for term in required_terms)


_SUFFIXES = ("ments", "ment", "ings", "ing", "ions", "ion", "ies", "es", "ed", "s")


def _stem(term: str) -> str:
    """Strip one common English suffix, keeping at least five letters."""
    for suffix in _SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= 5:
            return term[: -len(suffix)]
    return term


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

    # Scores can only be read as cosine similarity in a cosine-space collection.
    if collection.count() == 0 or (collection.metadata or {}).get("hnsw:space") != "cosine":
        return RetrievalResult(
            found=False,
            answer_context=FALLBACK,
            citations=[],
        )

    vector_store = ChromaVectorStore(
        chroma_collection=collection
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model(),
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
        similarity = cosine_similarity_from_score(result.score)

        if similarity is None or similarity < SIMILARITY_THRESHOLD:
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
    ignored = frozenset(UNIVERSITY_NAME_TERMS) if university_name else frozenset()
    if not _context_covers_query(query, answer_context, ignored):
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
