"""Structured official facts (data/official_facts.json), verified before use.

Each record holds one fact (a fee, a date, a merit formula, a closing merit, where a
programme runs, ...) and the exact excerpts that state it. The original URL, the date
of collection, the document edition and the file hash come from data/sources.json.

A record is used only when all of this is true:
- its source file is registered and still has its registered hash;
- every excerpt is found, in order, on the cited page;
- every number and date in its values is written in those excerpts;
- for a campus table, the ticked columns are exactly the campuses in the record.

A record that fails is dropped with a warning. Nothing is repaired or guessed.

``campus_status`` says how the campus is known. "stated": a source prints it.
"site context": the page prints no campus, but it belongs to the website of that campus;
the excerpt labelled "Campus basis (inferred)" shows why. "not stated": unknown, and the
fact is never presented as a fact about one campus.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from src.sources import DOCUMENT_DIR, ROOT, is_unchanged, read_snapshot, sources

logger = logging.getLogger(__name__)

FACTS_FILE = ROOT / "data" / "official_facts.json"

# Excerpt pieces separated by this marker must appear on the page in this order,
# each within MAX_GAP normalised characters of the previous one.
GAP = " … "
MAX_GAP = 800  # long enough for a table header and a row further down
# A web snapshot is one long page, so its pieces (section heading, row) are further apart.
MAX_SNAPSHOT_GAP = 6000


@dataclass(frozen=True)
class Excerpt:
    """Verbatim text from one page. ``label`` says what the excerpt shows."""

    label: str
    text: str
    citation: str


@dataclass(frozen=True)
class Fact:
    id: str
    kind: str
    university: str  # name used by src.request_filters.UNIVERSITY_PATTERNS
    values: Mapping[str, Any]
    evidence: tuple[Excerpt, ...]
    programmes: tuple[str, ...] = ()
    group: str = ""  # programme group(s) the fact covers, space separated
    campus: Optional[str] = None
    campus_status: str = ""  # "stated", "site context" or "not stated"
    category: str = ""
    period: str = ""
    citations: tuple[str, ...] = field(default=())

    def covers_group(self, group: str) -> bool:
        return not self.group or group in self.group.split()


def normalize_text(text: str) -> str:
    """Fold PDF extraction noise: ligatures, broken glyphs, case and whitespace."""
    text = unicodedata.normalize("NFKC", text).replace("\ufffd", "")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip().casefold()


_CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.\-]*\.(?:pdf|txt)), Page ([1-9]\d*)\]", re.I)


@lru_cache(maxsize=4)
def _reader(path: str):
    from pypdf import PdfReader

    return PdfReader(path)


@lru_cache(maxsize=256)
def page_text(source: str, page: int, directory: str) -> Optional[str]:
    """Normalised text of one page of a stored document; None when it cannot be read."""
    path = Path(directory) / source
    if not path.is_file():
        return None
    try:
        if path.suffix.lower() == ".txt":
            return normalize_text(read_snapshot(path)) if page == 1 else None
        pages = _reader(str(path)).pages
        return normalize_text(pages[page - 1].extract_text() or "") if page <= len(pages) else None
    except Exception:  # an unreadable file is missing evidence, never an answer
        logger.warning("Could not read %s page %s for verification.", source, page)
        return None


def excerpt_on_page(excerpt: Excerpt, directory: Path = DOCUMENT_DIR) -> bool:
    """True when every piece of ``excerpt`` appears, in order, on the cited page."""
    match = _CITATION_RE.fullmatch(excerpt.citation)
    if match is None:
        return False
    text = page_text(match[1], int(match[2]), str(directory))
    if not text:
        return False
    gap = MAX_SNAPSHOT_GAP if match[1].lower().endswith(".txt") else MAX_GAP
    pieces = [p.strip() for p in normalize_text(excerpt.text).split(normalize_text(GAP))]
    # The first piece may occur more than once (a heading and a menu entry), so each
    # occurrence is tried before the excerpt is rejected.
    start = text.find(pieces[0])
    while start >= 0:
        position = start + len(pieces[0])
        for piece in pieces[1:]:
            found = text.find(piece, position)
            if found < 0 or found - position > gap:
                break
            position = found + len(piece)
        else:
            return True
        start = text.find(pieces[0], start + 1)
    return False


# --- Checking values against the excerpts ----------------------------------------------

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# Counting and layout data, not facts printed as numbers.
_NOT_PRINTED = frozenset({"opens", "closes", "date", "places", "tentative", "part1", "table"})


def _number(token: str) -> float:
    return float(token.replace(",", "").rstrip("."))


def _numbers(text: str) -> set[float]:
    return {_number(token) for token in _NUMBER_RE.findall(text)}


def _value_numbers(value: Any, key: str = "") -> set[float]:
    if key in _NOT_PRINTED or isinstance(value, bool) or value is None:
        return set()
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, str):
        return _numbers(value)
    if isinstance(value, Mapping):
        return set().union(*(_value_numbers(v, k) for k, v in value.items()))
    return set().union(*(_value_numbers(v) for v in value))


def _date_is_printed(iso: str, printed: str) -> bool:
    """The day and month of ``iso`` are written next to each other in ``printed``."""
    day = date.fromisoformat(iso)
    month = _MONTHS[day.month - 1]
    return bool(re.search(
        rf"(?i)\b0?{day.day}(?:st|nd|rd|th)?\s+{month}[a-z]*|\b{month}[a-z]*\s+0?{day.day}\b", printed))


def _schedule_problems(values: Mapping[str, Any], text: str) -> list[str]:
    problems = []
    for item in [*values.get("windows", ()), *values.get("later", ()), *values.get("milestones", ())]:
        if normalize_text(item["printed"]) not in text:
            problems.append(f"date {item['printed']!r} is not in the excerpt")
        for key in ("opens", "closes", "date"):
            if key in item and not _date_is_printed(item[key], item["printed"]):
                problems.append(f"{item[key]} does not match {item['printed']!r}")
            if key in item and item[key][:4] not in text:
                problems.append(f"the year of {item[key]} is not in the excerpt")
    return problems


def _table_campuses(excerpt: Excerpt) -> list[str]:
    """Column names with "Yes" in a "header … row" excerpt of a campus table."""
    header, row = excerpt.text.split(GAP)
    names = [cell.strip() for cell in header.split("|")][1:]
    names[-1] = names[-1].split(" Under-Graduate")[0]
    return [name for name, cell in zip(names, row.split("|")[1:]) if cell.strip() == "Yes"]


def fact_problems(fact: Fact, directory: Path = DOCUMENT_DIR) -> list[str]:
    """Reasons a fact cannot be used; empty when its evidence supports every value."""
    problems = [f"excerpt not found on {e.citation}: {e.label}"
                for e in fact.evidence if not excerpt_on_page(e, directory)]
    text = " ".join(e.text for e in fact.evidence)
    plain = normalize_text(text)
    missing = _value_numbers(fact.values) - _numbers(text)
    if missing:
        problems.append(f"numbers not written in the excerpts: {sorted(missing)}")
    if fact.kind == "schedule":
        problems += _schedule_problems(fact.values, plain)
    if fact.kind == "programme":
        cities = [place["city"] for place in fact.values["places"] if place["city"]]
        problems += [f"campus {c} is not written in the excerpts"
                     for c in cities if c.casefold() not in plain]
        if fact.values.get("table") and sorted(_table_campuses(fact.evidence[0])) != sorted(cities):
            problems.append("the ticked campuses in the table differ from the record")
    if fact.campus and fact.campus.casefold() not in plain:
        problems.append(f"campus {fact.campus} is not written in the excerpts")
    return problems


# --- Loading -------------------------------------------------------------------------

def _fact(record: Mapping[str, Any]) -> Fact:
    evidence = tuple(Excerpt(e["label"], e["excerpt"], f"[{e['source']}, Page {e['page']}]")
                     for e in record["evidence"])
    return Fact(
        id=record["id"], kind=record["kind"], university=record["university"],
        values=record["values"], evidence=evidence,
        programmes=tuple(record.get("programmes", ())), group=record.get("group", ""),
        campus=record.get("campus"), campus_status=record.get("campus_status", ""),
        category=record.get("category", ""), period=record.get("period", ""),
        citations=tuple(dict.fromkeys(e.citation for e in evidence)),
    )


def load_facts(path: Path = FACTS_FILE) -> tuple[Fact, ...]:
    """Every record of the facts file, not yet verified."""
    return tuple(_fact(r) for r in json.loads(path.read_text(encoding="utf-8"))["facts"])


def _sources_of(fact: Fact) -> set[str]:
    return {match[1] for c in fact.citations if (match := _CITATION_RE.fullmatch(c))}


@lru_cache(maxsize=1)
def verified_facts() -> tuple[Fact, ...]:
    """The facts whose stored sources are unchanged and support every value."""
    try:
        facts = load_facts()
    except (OSError, ValueError, KeyError):
        logger.warning("The facts file %s could not be read.", FACTS_FILE.name)
        return ()
    kept = []
    for fact in facts:
        problems = [f"{file} is not registered or has changed"
                    for file in sorted(_sources_of(fact)) if not is_unchanged(file)]
        problems = problems or fact_problems(fact)
        if problems:
            logger.warning("Fact dropped (%s): %s", fact.id, "; ".join(problems))
        else:
            kept.append(fact)
    return tuple(kept)


def find_facts(kind: str, university: Optional[str] = None) -> list[Fact]:
    return [f for f in verified_facts()
            if f.kind == kind and (university is None or f.university == university)]


def excerpts_missing_from(file: str, path: Path) -> list[str]:
    """Ids of facts that cite ``file`` but whose excerpts are not in the copy at ``path``.

    Used by the refresh command before a changed page replaces the stored one.
    """
    page_text.cache_clear()
    _reader.cache_clear()
    broken = []
    for fact in load_facts():
        cited = [e for e in fact.evidence if e.citation.startswith(f"[{file}, ")]
        if any(not excerpt_on_page(e, path.parent) for e in cited):
            broken.append(fact.id)
    page_text.cache_clear()
    _reader.cache_clear()
    return broken


def provenance(fact: Fact) -> list[dict[str, str]]:
    """URL, collection date, edition and hash of every source a fact cites."""
    return [{"file": s.file, "url": s.url or "", "retrieved_on": s.retrieved_on,
             "edition": s.edition, "sha256": s.sha256}
            for file in sorted(_sources_of(fact)) if (s := sources().get(file))]


def citations_of(facts: Iterable[Fact]) -> list[str]:
    return list(dict.fromkeys(c for fact in facts for c in fact.citations))
