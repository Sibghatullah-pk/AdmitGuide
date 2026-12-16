"""Typed starter for closed-world prospectus retrieval."""

from typing import Optional

from src.schemas import RetrievalResult


def search_prospectus(
    query: str, university: Optional[str] = None
) -> RetrievalResult:
    """Return cited prospectus context or the exact closed-world fallback."""
    raise NotImplementedError("Implement local vector retrieval and the 0.72 cutoff.")
