"""Typed starter for local prospectus ingestion."""

from pathlib import Path


def ingest_pdf_directory(
    input_dir: Path = Path("data/raw_pdfs"),
    persist_dir: Path = Path("chroma_db"),
) -> int:
    """Ingest official prospectus PDFs and return the number of indexed nodes."""
    raise NotImplementedError("Implement PDF parsing, metadata tagging, and indexing.")
