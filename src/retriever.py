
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
    # Words that name the kind of answer wanted, like "criteria" above. Passages
    # say "need to have" or "must" as often as "required".
    "requirement",
    "requirements",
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
    if score is None or not math.isfinite(score) or score <= 0:
        return None
    similarity = 1.0 + math.log(score)
    # Cosine similarity lies in [-1, 1]; anything else means the score is not
    # what this conversion assumes, so the passage is not trusted.
    if not math.isfinite(similarity) or not -1.0 - 1e-6 <= similarity <= 1.0 + 1e-6:
        return None
    return similarity


def normalize_university(university: str) -> Optional[str]:
    """Convert university aliases into canonical names."""
    return UNIVERSITY_ALIASES.get(university.strip().lower())


# Words of the university names. When a university filter is applied the
# metadata already guarantees the university, and many chunks never repeat its
# name (most COMSATS chunks do not contain "COMSATS").
UNIVERSITY_NAME_TERMS = {
    word for alias in UNIVERSITY_ALIASES for word in re.findall(r"[a-z]+", alias)
}


# Short domain terms that the six-letter word rule misses. Each entry is
# (pattern that finds the term in the query, pattern the passage must contain).
# Acronyms that are also English words (NET, ACT, SAT, AI) count only in capitals.
_DOMAIN_TERMS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = tuple(
    (re.compile(query_pattern), re.compile(passage_pattern))
    for query_pattern, passage_pattern in (
        (r"(?i)\b(?:fees?|tuition|charges?|dues)\b", r"(?i)\b(?:fees?|tuition|charges|dues)\b"),
        (r"\bNET\b", r"\bNET\b|(?i:nust\s+entry\s+test)"),
        (r"(?i)\bnts\b", r"\bNTS\b|(?i:national\s+testing\s+service)"),
        (r"(?i)\bnat\b", r"\bNAT\b|(?i:national\s+aptitude\s+test)"),
        (r"(?i)\bcbt\b", r"\bCBT\b|(?i:computer[\s-]+based\s+test)"),
        (r"(?i)\bcs\b", r"\bCS\b|(?i:computer\s+science)"),
        (r"\bAI\b", r"\bAI\b|(?i:artificial\s+intelligence)"),
        (r"(?i)\bmbbs\b", r"(?i)\bmbbs\b"),
        (r"(?i)\bbba\b", r"\bBBA\b|(?i:business\s+administration)"),
        (r"(?i)\bf\.?\s?sc\b", r"(?i)\bf\.?\s?sc\b|\bHSSC\b|intermediate"),
        (r"(?i)\bmatric\b", r"(?i)\bmatric|\bSSC\b"),
        (r"(?i)\becat\b", r"(?i)\becat\b"),
        (r"(?i)\bmdcat\b", r"(?i)\bmdcat\b"),
        (r"\bSAT\b", r"\bSAT\b"),
        (r"\bACT\b", r"\bACT\b"),
    )
)
# Capitalised tokens that never name the subject on their own.
_NON_SUBJECT_ACRONYMS = {"BS", "MS", "BSC", "MSC", "PHD", "UG", "PG", "PKR", "RS", "USD"}
_KNOWN_ACRONYMS = {"NET", "NTS", "NAT", "CBT", "CS", "AI", "MBBS", "BBA", "FSC", "ECAT",
                   "MDCAT", "SAT", "ACT"}


def _domain_patterns(query: str, ignored_terms: frozenset[str]) -> list[re.Pattern[str]]:
    """Short subject terms (NET, NTS, CBT, CS, fee, other acronyms) named in ``query``."""
    patterns = [passage for trigger, passage in _DOMAIN_TERMS if trigger.search(query)]
    for acronym in sorted(set(re.findall(r"\b[A-Z]{2,6}\b", query))):
        lowered = acronym.lower()
        if (acronym in _KNOWN_ACRONYMS or acronym in _NON_SUBJECT_ACRONYMS
                or lowered in ignored_terms):
            continue
        patterns.append(re.compile(rf"(?i)\b{re.escape(acronym)}\b"))
    return patterns


def _passage_about_subject(
    query: str, passage: str, ignored_terms: frozenset[str] = frozenset()
) -> bool:
    """A single passage must name every short subject term of the query.

    This drops passages that only share the topic area, such as a course table
    returned for a fee question or eligibility rules returned for a CBT question.
    University names are never required here: the metadata filter, or the check
    over all kept passages, decides the university.
    """
    ignored = ignored_terms | frozenset(UNIVERSITY_NAME_TERMS)
    return all(pattern.search(passage) for pattern in _domain_patterns(query, ignored))


def _subject_patterns(query: str, ignored_terms: frozenset[str]) -> list[re.Pattern[str]]:
    """Patterns the kept passages together must match to answer the query."""
    patterns = _domain_patterns(query, ignored_terms)
    for term in re.findall(r"\b[a-zA-Z]{6,}\b", query):
        lowered = term.lower()
        if lowered not in GENERIC_QUERY_TERMS and lowered not in ignored_terms:
            patterns.append(re.compile(re.escape(_stem(lowered)), re.IGNORECASE))
    return patterns


def _context_covers_query(
    query: str, context: str, ignored_terms: frozenset[str] = frozenset()
) -> bool:
    """True when ``context`` mentions every subject term of ``query``.

    Long words (six letters or more, not generic) are compared by a light stem,
    so "requirement" matches "required" while an absent subject ("underwater")
    fails. Short domain terms such as NET, NTS, NAT, CBT, CS and "fee" are
    matched as words or by their expansion ("National Aptitude Test").
    """
    return all(pattern.search(context) for pattern in _subject_patterns(query, ignored_terms))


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
    coverage_query: Optional[str] = None,
) -> RetrievalResult:
    """Return cited prospectus context or the exact closed-world fallback.

    ``query`` is embedded for the search. Subject checks use ``coverage_query``
    when given (the student's own question when ``query`` is a rewrite), so a
    rewritten query can never loosen what the evidence must mention.
    """
    subject = (coverage_query or query or "").strip()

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

    ignored = frozenset(UNIVERSITY_NAME_TERMS) if university_name else frozenset()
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

        # Each passage must name the query's short subject terms on its own; a
        # passage that only shares the topic area is dropped.
        if not _passage_about_subject(subject, result.node.get_content(), ignored):
            continue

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
    if not _context_covers_query(subject, answer_context, ignored):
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
