"""Register of official source documents (data/sources.json).

Every file in data/raw_pdfs that the app may cite is listed there with its
original URL, the date it was collected, its edition and a SHA-256 hash of the
stored file. PDFs and website snapshots use the same citation format,
``[file, Page N]``; a website snapshot is a text file and always has one page.

Website text is untrusted data. It is stored, searched and quoted, and nothing in
it is ever followed as an instruction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = ROOT / "data" / "sources.json"
DOCUMENT_DIR = ROOT / "data" / "raw_pdfs"

# How the stored file was made, and how the app names it to a student.
KIND_LABELS = {
    "pdf": "official PDF",
    "web_print": "official web page, saved as PDF",
    "web_snapshot": "official web page, text snapshot",
    "transcription": "official image, transcribed by hand",
    "pdf_extract": "official PDF, programme columns copied by hand",
    "web_menu": "official website menu, copied by hand",
}
HEADER_END = "--- page text ---"


@dataclass(frozen=True)
class Source:
    file: str
    university: str
    title: str  # short name shown to students
    url: Optional[str]  # None when the original address was never recorded
    kind: str  # a key of KIND_LABELS
    edition: str
    retrieved_on: str  # ISO date
    sha256: str
    campus: Optional[str] = None
    note: str = ""

    @property
    def is_website(self) -> bool:
        return self.kind != "pdf"


def file_hash(path: Path) -> str:
    """SHA-256 of a stored file; text files are hashed with normalised line ends."""
    data = path.read_bytes()
    if path.suffix.lower() == ".txt":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def snapshot_body(text: str) -> str:
    """The page text of a snapshot, without the header that records where it came from."""
    return text.split(HEADER_END, 1)[-1].strip()


def read_snapshot(path: Path) -> str:
    return snapshot_body(path.read_text(encoding="utf-8"))


def load_manifest(path: Path = SOURCES_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["sources"]


@lru_cache(maxsize=1)
def sources() -> dict[str, Source]:
    """Registered sources by file name; empty when the register cannot be read."""
    try:
        records = load_manifest()
    except (OSError, ValueError, KeyError):
        logger.warning("The source register %s could not be read.", SOURCES_FILE.name)
        return {}
    names = Source.__dataclass_fields__
    return {r["file"]: Source(**{k: v for k, v in r.items() if k in names}) for r in records}


@lru_cache(maxsize=128)
def is_unchanged(file: str) -> bool:
    """True when the stored file still has the hash it was registered with."""
    source = sources().get(file)
    path = DOCUMENT_DIR / file
    return source is not None and path.is_file() and file_hash(path) == source.sha256


CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.\-]*\.(?:pdf|txt)), Page ([1-9]\d*)\]",
                         re.IGNORECASE)


def source_for(citation: str) -> Optional[Source]:
    match = CITATION_RE.fullmatch(citation.strip())
    return sources().get(match[1]) if match else None


def source_link(citation: str) -> str:
    """Markdown for one citation: a short clickable title, or the citation itself."""
    match = CITATION_RE.fullmatch(citation.strip())
    source = source_for(citation)
    if match is None or source is None:
        return citation
    label = source.title if source.is_website else f"{source.title}, p. {match[2]}"
    if not source.url:
        return label
    anchor = f"#page={match[2]}" if source.kind == "pdf" else ""
    return f"[{label}]({source.url}{anchor})"


def link_citations(text: str) -> str:
    """Replace every registered ``[file, Page N]`` in ``text`` with its short link."""
    return CITATION_RE.sub(lambda m: source_link(m.group(0)), text)


def describe_source(citation: str) -> str:
    """One line for the Evidence section: what the source is and when it was collected."""
    source = source_for(citation)
    if source is None:
        return citation
    edition = "" if source.edition.startswith("Collected") else source.edition
    parts = [KIND_LABELS.get(source.kind, source.kind), edition,
             f"collected {source.retrieved_on}"]
    return "; ".join(part for part in parts if part)


def source_line(citations: list[str] | tuple[str, ...]) -> str:
    """"Source: [file, Page N]" for an answer. A long list names each document once; the
    other pages stay in the answer's citations and its Evidence section."""
    shown = list(dict.fromkeys(citations))
    if len(shown) > 4:
        shown = list({c.split(", Page ")[0]: c for c in reversed(shown)}.values())[::-1]
    return f"{'Source' if len(shown) == 1 else 'Sources'}: {', '.join(shown)}"
