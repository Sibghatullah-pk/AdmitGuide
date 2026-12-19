"""Choose the exact passages that answer a question, or nothing.

Retrieval finds passages on the right subject. That is not the same as finding an
answer, so this module checks whether the retrieved text states what was asked:

- a fee question needs an amount for the fee type and unit named in the question;
- an eligibility question needs a stated condition for the test or programme named;
- a closing-merit question needs a published closing figure.

When no retrieved text passes, the caller returns the exact fallback. Everything
returned is verbatim text from the retrieved passages (or a verified catalog
excerpt from a retrieved page) with its citation. Table rows keep their headings.

PDF text order is not always page order. On the NUST guide the extracted text puts
the first NET eligibility rule right after the ACT/SAT paragraph, although the page
prints it under "ELIGIBILITY CRITERIA". Sections and "as follows:" joins are
therefore checked against the printed positions on the cited page.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from src.catalog import GAP, CatalogEntry, verified_catalog
from src.facts import find_facts
from src.request_filters import (
    CITY_RE,
    UNIVERSITY_PATTERNS,
    field_pattern,
    mentioned_fields,
)
from src.retriever import UNIVERSITY_NAME_TERMS, _domain_patterns, _stem
from src.tools import CITATION_PATTERN, normalize_university

logger = logging.getLogger(__name__)

PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_pdfs"
SOURCE_PASSAGE_RE = re.compile(
    r"Source: (\[[^\[\]\n]+\])\n(.*?)(?=\n\nSource: \[|\Z)", re.DOTALL
)

# Topics where a paraphrase can keep every number right and still change the meaning
# (whose fee, which criterion, which year). Answers are exact text, never a model's words.
_SENSITIVE_RE = re.compile(
    r"\bfees?\b|\btuition\b|\bcharges?\b|\bdues\b|\beligib|\bcriteri|\brequire"
    r"|\bminimum\b|\bmerit\b|\baggregate\b|\bclosing\b|\bcut-?off\b|\bmarks\b|%",
    re.IGNORECASE,
)


def is_sensitive_topic(text: str) -> bool:
    """Fees, eligibility, requirements and merit: facts shown only in exact wording."""
    return bool(_SENSITIVE_RE.search(text))


@dataclass(frozen=True)
class Quote:
    text: str
    citation: str
    section: str = ""  # printed heading the text stands under, when it was read by section


@dataclass(frozen=True)
class DirectAnswer:
    markdown: str
    citations: list[str]


# --- Splitting passages into sentences and table rows -------------------------------

WRAP_LINE_CHARS = 60
MAX_QUOTES = 5
MAX_SECTION_ITEMS = 10
MAX_QUOTE_CHARS = 420
# Units that state something (a rule, an amount, an option) rather than a heading.
_STATEMENT_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|can|must|will|shall|should|may|has|have|need|needs"
    r"|remains?|offers?|appear|required|requires?|apply|payable|charged|contribute)\b"
)
# No sentence break after these abbreviations ("Rs. 12,000", "w.e.f. Fall", "Cr.Hr. (Rs.)").
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Rs\.)(?<!No\.)(?<!Hr\.)(?<!Cr\.)(?<!e\.g\.)(?<!i\.e\.)(?<!w\.e\.f\.)(?<!Engg\.)(?<!Dr\.)"
    r"(?<=[.!?;])\s+(?=[A-Z0-9(])|(?<=:-)\s+|(?<=:)\s+(?=[A-Z])"
)
_AMOUNT_RE = re.compile(
    r"(?i)(?:\b(?:rs|pkr|usd)\b\.?|\$)\s*\d[\d,]*|\b\d{1,3}(?:,\d{3})+\b|\b\d[\d,]*\s*(?:pkr|usd|rupees)\b"
)


def _joined_lines(lines: Sequence[str]) -> list[str]:
    """Join wrapped lines; short lines (table rows, headings) stay separate."""
    units: list[str] = []
    current = ""
    for raw in lines:
        line = re.sub(r"\s{2,}", " ", raw).strip()
        if not line:
            continue
        current = f"{current} {line}".strip() if current else line
        if len(line) < WRAP_LINE_CHARS or line.endswith((".", ":", ";", "!", "?", ":-")):
            units.append(current)
            current = ""
    if current:
        units.append(current)
    return units


def passage_sentences(body: str) -> list[str]:
    """Sentences and table rows of one passage, in extracted-text order."""
    return [
        part.strip()
        for unit in _joined_lines(body.splitlines())
        for part in _SENTENCE_SPLIT_RE.split(unit)
        if len(part.strip()) > 2
    ]


def _introduces_next(sentence: str) -> bool:
    return sentence.rstrip().endswith((":", ":-", "following", "as follows"))


def _is_row(unit: str) -> bool:
    """A table row or list item with an amount, not a sentence."""
    return bool(_AMOUNT_RE.search(unit)) and not _STATEMENT_RE.search(unit)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


# --- Printed positions on the cited page ---------------------------------------------

@dataclass(frozen=True)
class _Line:
    x: float
    y: float
    text: str


@lru_cache(maxsize=64)
def _page_lines(source: str, page: int, pdf_dir: str) -> tuple[_Line, ...]:
    """Text lines of a PDF page with their printed positions; empty when unreadable."""
    path = Path(pdf_dir) / source
    if path.suffix.lower() != ".pdf" or not path.is_file():
        return ()
    found: list[_Line] = []

    def visit(text, cm, tm, _font, _size):
        text = text.strip()
        if not text:
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        if found and abs(found[-1].y - y) < 1 and abs(found[-1].x - x) < 1:
            found[-1] = _Line(x, y, f"{found[-1].text} {text}")
        else:
            found.append(_Line(x, y, text))

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if not 1 <= page <= len(reader.pages):
            return ()
        reader.pages[page - 1].extract_text(visitor_text=visit)
    except Exception:  # an unreadable page gives no position evidence
        logger.warning("Could not read positions on %s page %s.", source, page)
        return ()
    return tuple(found)


def _cited_lines(citation: str) -> tuple[_Line, ...]:
    match = CITATION_PATTERN.fullmatch(citation)
    if match is None:
        return ()
    return _page_lines(match["source"], int(match["page"]), str(PDF_DIR))


@lru_cache(maxsize=64)
def _page_text(citation: str) -> str:
    """Full text of a retrieved page. A retrieved chunk can end before the section it
    belongs to; the rest of the same cited page is still the same evidence."""
    match = CITATION_PATTERN.fullmatch(citation)
    path = PDF_DIR / match["source"] if match else None
    if path is None or path.suffix.lower() != ".pdf" or not path.is_file():
        return ""
    try:
        from pypdf import PdfReader

        return PdfReader(str(path)).pages[int(match["page"]) - 1].extract_text() or ""
    except Exception:  # an unreadable page adds no evidence
        return ""


def _locate(lines: Sequence[_Line], text: str) -> list[_Line]:
    """Lines that contain the start of ``text`` (or all of it)."""
    key = _squash(text)[:24]
    return [line for line in lines if key and key in _squash(line.text)] if len(key) > 3 else []


def printed_after(citation: str, first: str, second: str) -> Optional[bool]:
    """Whether ``second`` is printed just below (or beside) the end of ``first``.

    None when the page or either text cannot be located, so nothing is claimed.
    """
    lines = _cited_lines(citation)
    tail = _squash(first)[-24:]
    ends = [line for line in lines if len(tail) > 3 and tail in _squash(line.text)]
    ends = ends or _locate(lines, first)
    starts = _locate(lines, second)
    if not ends or not starts:
        return None
    return any(-3 <= end.y - start.y <= 45 and abs(end.x - start.x) <= 200
               for end in ends for start in starts)


def _is_caps_heading(text: str) -> bool:
    return text.isupper() and sum(ch.isalpha() for ch in text) >= 8


def printed_section(citation: str, heading: re.Pattern[str]) -> tuple[str, list[str]]:
    """(heading, units) printed under a capital-letter heading, by position on the page."""
    lines = _cited_lines(citation)
    for head in lines:
        if not (_is_caps_heading(head.text) and heading.search(head.text)):
            continue
        column = [ln for ln in lines if head.x - 20 <= ln.x <= head.x + 120 and ln.y < head.y - 1]
        stops = [ln.y for ln in column if _is_caps_heading(ln.text)]
        bottom = max(stops) if stops else float("-inf")
        inside = [ln for ln in column if ln.y > bottom and re.search(r"[A-Za-z]", ln.text)]
        inside.sort(key=lambda ln: (-ln.y, ln.x))
        if inside:
            return head.text, _joined_lines([ln.text for ln in inside])
    return "", []


def printed_columns(citation: str, title: str, row: str) -> list[tuple[str, str]]:
    """(column heading, amount) for a table row with several amounts, by printed position.

    Empty when any amount or heading cannot be placed, so a column is never guessed.
    """
    amounts = [m.group(0).strip() for m in _AMOUNT_RE.finditer(row)]
    label = row[:_AMOUNT_RE.search(row).start()].strip() if amounts else ""
    lines = _cited_lines(citation)
    titles = _locate(lines, title)
    if len(amounts) < 2 or not titles:
        return []
    for start in _locate(lines, label):
        cells = sorted((ln for ln in lines if abs(ln.y - start.y) <= 10 and ln.x > start.x
                        and _AMOUNT_RE.fullmatch(ln.text)), key=lambda ln: ln.x)
        above = [ln.y for ln in titles if ln.y > start.y]
        if [cell.text for cell in cells] != amounts or not above:
            continue
        xs = [cell.x for cell in cells]
        width = min(b - a for a, b in zip(xs, xs[1:]))
        edges = [xs[0] - width, *((a + b) / 2 for a, b in zip(xs, xs[1:])), float("inf")]
        heads = [ln for ln in lines if start.y < ln.y < min(above)
                 and re.search(r"[A-Za-z]", ln.text)]
        heads.sort(key=lambda ln: -ln.y)
        columns = [" ".join(ln.text for ln in heads if low <= ln.x < high)
                   for low, high in zip(edges, edges[1:])]
        if all(columns):
            return list(zip(columns, amounts))
    return []


# --- What the question asks --------------------------------------------------------

_FEE_RE = re.compile(r"(?i)\b(?:fees?|tuition|charges?|dues)\b")
_REFUND_RE = re.compile(r"(?i)\b(?:non-?)?refund\w*")
_PAYMENT_RE = re.compile(
    r"(?i)\b(?:when|deadline|how)\b.{0,40}\b(?:pay|paid|payable|payment|deposit(?:ed)?|submit(?:ted)?)\b"
)
_PAY_STATEMENT_RE = re.compile(r"(?i)\b(?:pay|paid|payable|deposit(?:ed)?|challan)\b")
_CLOSING_RE = re.compile(r"(?i)\bclosing\b|\bcut-?offs?\b|\blast\s+merit\b|\bmerit\s+list\b")
_CONDITION_RE = re.compile(
    r"(?i)\b(?:must|need(?:s|ed)?\s+to|required?|requires|minimum|at\s+least|eligible"
    r"|can\s+apply|mandatory|should\s+have|subject\s+to|valid\s+nts)\b|\d\s*%"
)
_ELIGIBILITY_HEADING_RE = re.compile(r"(?i)\beligibility\b")
_UNITS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    ("per credit hour", re.compile(r"(?i)credit\s*hours?|\bcr\.?\s*hr"),
     re.compile(r"(?i)per\s+credit\s*hour|per\s+cr\.?\s*hr")),
    ("per semester", re.compile(r"(?i)\bsemester"),
     re.compile(r"(?i)per\s+semester|each\s+semester|1st\s+semester|first\s+semester")),
    ("per year", re.compile(r"(?i)\b(?:per|a)\s+(?:year|annum)\b|\bannual|\byearly\b"),
     re.compile(r"(?i)per\s+(?:year|annum)|/\s*year|\bannual|\byearly\b")),
)
_FEE_TYPES: tuple[tuple[str, str], ...] = (
    (r"\btuition\b", r"\btuition\b"),
    (r"\badmission\s+(?:fee|charge|due)s?\b", r"\badmission\s+(?:fee|charge|due)s?\b"),
    *((rf"\b{word}", rf"\b{word}") for word in (
        "security", "processing", "transcript", "hostel", "transport", "library",
        "exam", "registration", "transfer", "late", "lab", "retake", "freeze",
        "rechecking", "endowment", "scholarship", "health", "activit", "miscellaneous",
    )),
)


def question_topics(question: str) -> list[str]:
    """The sensitive facts a question asks for, in answer order."""
    topics = []
    if _FEE_RE.search(question) or _REFUND_RE.search(question):
        topics.append("refund" if _REFUND_RE.search(question)
                      else "payment" if _PAYMENT_RE.search(question) else "fee")
    if _CLOSING_RE.search(question):
        topics.append("closing merit")
    rest = _CLOSING_RE.sub(" ", _FEE_RE.sub(" ", question))
    if re.search(r"(?i)\beligib|\bcriteri|\brequire|\bminimum\b|\bmarks\b|\baggregate\b|%", rest):
        topics.append("eligibility")
    elif re.search(r"(?i)\bmerit\b", rest) and not topics:
        topics.append("closing merit")
    return topics


def _universities(question: str) -> list[str]:
    return [normalize_university(name) for name, pattern in UNIVERSITY_PATTERNS
            if pattern.search(question)]


def _catalog_matches(question: str, fields: Sequence[str]) -> list[CatalogEntry]:
    universities = _universities(question)
    return [
        entry for entry in verified_catalog()
        if entry.university in universities
        and any(f in entry.fields or field_pattern(f).search(entry.program_name) for f in fields)
    ]


def source_campus(source: str) -> Optional[tuple[str, str]]:
    """(campus, note) when a fee document is verified to belong to one campus only."""
    for fact in find_facts("fee"):
        if fact.campus and any(c.startswith(f"[{source},") for c in fact.citations):
            page = ("fee page of the Islamabad campuses" if fact.campus_status == "site context"
                    else f"{fact.campus} Campus page")
            return fact.campus, f"These amounts are from the {page}."
    return None


# --- Fees -------------------------------------------------------------------------

_TABLE_TITLE_RE = re.compile(
    r"(?i)fee\s+structure|programs?\s+tuition\s+fee|charges\s+amount|\(in\s+(?:pkr|usd)\)"
)
_PROGRAMME_ROW_RE = re.compile(r"^\W*(?:BS|BE|BBA|MBA|MS|PhD|LLB|MBBS|Bachelors?|Masters?)\b")


def _header_block(units: list[str], start: int) -> str:
    """Headings directly above a table run, from the table title when there is one."""
    block: list[str] = []
    index = start - 1
    while index >= 0 and len(block) < 14:
        unit = units[index]
        if _is_row(unit) or (_STATEMENT_RE.search(unit) and not _introduces_next(unit)):
            break
        block.insert(0, unit)
        if _TABLE_TITLE_RE.search(unit) or (_introduces_next(unit) and _STATEMENT_RE.search(unit)):
            # Web pages print a breadcrumb before the title on the same line.
            title = list(re.finditer(r"(?i)fee\s+structure", block[0]))
            if len(title) > 1:
                block[0] = block[0][title[-1].start():]
            return " ".join(block)
        index -= 1
    for position in range(index, -1, -1):  # a later part of the same table
        if _TABLE_TITLE_RE.search(units[position]):
            local = block[-1] if block and block[-1].isupper() else ""
            return units[position] + (GAP + local if local else "")
    return ""


def _by_column(
    citation: str, header: str, rows: list[str], fields: Sequence[str]
) -> list[tuple[str, list[str]]]:
    """(heading, rows) per programme-group column, each row with its own amount only.

    "Tuition Fee (per semester) 216,750 302,950" belongs to two groups of programmes.
    When the printed page does not show which amount is whose, the row is dropped.
    """
    grouped: dict[str, list[str]] = {}
    plain: list[str] = []
    for row in rows:
        if not re.search(r"[A-Za-z]{2}", _AMOUNT_RE.sub(" ", row)):
            continue  # a bare amount: its label is elsewhere on the page
        if len(_AMOUNT_RE.findall(row)) < 2 or _PROGRAMME_ROW_RE.search(row):
            plain.append(row)  # one amount, or one programme with a labelled value each
            continue
        columns = printed_columns(citation, header, row)
        starts = [header.find(heading) for heading, _amount in columns]
        if not columns or min(starts) <= 0:
            continue
        title = header[:min(starts)].strip()
        label = row[:_AMOUNT_RE.search(row).start()].strip()
        for index, (heading, amount) in enumerate(columns):
            key = f"{title}{GAP if index else ' '}{heading}"
            grouped.setdefault(key, []).append(f"{label}{GAP if index else ' '}{amount}")
    named = {key: value for key, value in grouped.items()
             if any(field_pattern(f).search(key) for f in fields)}
    return ([(header, plain)] if plain else []) + list((named or grouped).items())


def _degree_row(row: str) -> bool:
    """"BBA / BS Rs. 12,000": a row for whole degree levels, not for one programme."""
    words = re.findall(r"[A-Za-z]+", _AMOUNT_RE.sub(" ", row))
    return bool(words) and all(w.upper() in {"BS", "BE", "BBA", "MBA", "MS", "PHD", "PKR", "RS"}
                               for w in words)


def _fee_quotes(question: str, citation: str, body: str, fields: Sequence[str]) -> list[Quote]:
    types = [re.compile(passage, re.I) for trigger, passage in _FEE_TYPES
             if re.search(trigger, question, re.I)]
    units_wanted = [passage for _name, trigger, passage in _UNITS if trigger.search(question)]
    wanted = [*types, *units_wanted]
    units = passage_sentences(body)
    quotes: list[Quote] = []
    index = 0
    while index < len(units):
        unit = units[index]
        if not _is_row(unit):
            if (_AMOUNT_RE.search(unit) and _FEE_RE.search(unit)
                    and all(p.search(unit) for p in wanted)
                    and (not fields or any(field_pattern(f).search(unit) for f in fields))):
                quotes.append(Quote(unit, citation))
            index += 1
            continue
        end = index
        while end < len(units) and _is_row(units[end]):
            end += 1
        run = rows = units[index:end]
        header = _header_block(units, index)
        index = end
        if header and _introduces_next(header) and printed_after(citation, header, rows[0]) is False:
            continue  # text order joined two separate parts of the page
        for pattern in wanted:
            # A qualifier written in some rows must be in the row; otherwise the heading has it.
            if any(pattern.search(row) for row in rows):
                rows = [row for row in rows if pattern.search(row)]
            elif not pattern.search(header):
                rows = []
        if fields and any(_PROGRAMME_ROW_RE.search(row) for row in rows):
            rows = [row for row in rows if any(field_pattern(f).search(row) for f in fields)
                    or (_degree_row(row) and re.search(r"\bBS\b", row))]
        if not header:
            # Two figures without column headings cannot be read; one labelled figure can.
            rows = [row for row in rows if len(_AMOUNT_RE.findall(row)) == 1 and _FEE_RE.search(row)]
            quotes += [Quote(row, citation) for row in rows]
        for heading, group in _by_column(citation, header, rows, fields) if header else ():
            if len(group) > 1:  # one heading, one quote per row
                quotes += [Quote(row, citation, heading) for row in group]
            else:  # GAP marks rows of the table that were left out
                joiner = " " if group[0] is run[0] else GAP
                quotes.append(Quote(f"{heading}{joiner}{group[0]}", citation))
    return quotes


_INTERNATIONAL_RE = re.compile(r"(?i)\b(?:international|foreign|overseas)\b")
_NATIONAL_RE = re.compile(r"(?i)\b(?:national|local|domestic|pakistani)\b")


def _other_category(question: str, text: str) -> bool:
    """Whether ``text`` states a fee for the student category that was not asked about."""
    if _INTERNATIONAL_RE.search(question):
        return bool(_NATIONAL_RE.search(text)) and not _INTERNATIONAL_RE.search(text)
    if _NATIONAL_RE.search(question):
        return bool(_INTERNATIONAL_RE.search(text)) and not _NATIONAL_RE.search(text)
    return False


def _fee_answer(question: str, passages: list[tuple[str, str]]) -> tuple[list[Quote], list[str]]:
    fields = mentioned_fields(question)
    cities = {m.group(1).casefold() for m in CITY_RE.finditer(question)}
    notes: list[str] = []
    usable: list[tuple[str, str]] = []
    for citation, body in passages:
        scope = source_campus(citation[1:].split(",", 1)[0])
        if scope and cities and scope[0].casefold() not in cities:
            continue  # a fee page of another campus is not evidence for this one
        if scope and scope[1]:
            notes.append(scope[1])
        usable.append((citation, body))
    retrieved = {citation for citation, _ in usable}
    if fields:
        wanted = [passage for _n, trigger, passage in _UNITS if trigger.search(question)]
        only_tuition = not any(re.search(t, question, re.I) for t, _ in _FEE_TYPES[1:])
        quotes = [
            Quote(fee.excerpt.text, fee.excerpt.citation)
            for entry in _catalog_matches(question, fields) for fee in entry.fees
            if only_tuition and fee.excerpt.citation in retrieved
            and all(p.search(fee.excerpt.text) for p in wanted)
            and not _other_category(question, fee.excerpt.text)
        ]
        if quotes:
            return quotes, notes
    quotes = [q for citation, body in usable for q in _fee_quotes(question, citation, body, fields)
              if not _other_category(question, f"{q.section} {q.text}")]
    # Stable order: tuition first.
    quotes.sort(key=lambda q: "tuition" not in f"{q.section} {q.text}".lower())
    return quotes, notes


def _statement_quotes(
    question: str, passages: list[tuple[str, str]], statement: re.Pattern[str]
) -> list[Quote]:
    """Sentences that match ``statement`` and name the fee type asked about."""
    types = [re.compile(passage, re.I) for trigger, passage in _FEE_TYPES
             if re.search(trigger, question, re.I)]
    return [
        Quote(unit, citation)
        for citation, body in passages for unit in passage_sentences(body)
        if statement.search(unit) and _STATEMENT_RE.search(unit) and _FEE_RE.search(unit)
        and all(p.search(unit) for p in types)
    ]


# --- Eligibility ------------------------------------------------------------------

_PROGRAMME_HEADING_RE = re.compile(r"^\W*(?:Bachelors?|BS|BE|BBA|B\.?Sc|LLB|MBBS)\b")
_TEXT_HEADING_RE = re.compile(r"(?i)^\W*eligibility(?:\s+criteria)?\W*$")
# Browser print furniture between the content and the page end.
_FURNITURE_RE = re.compile(r"^\(?https?:|^\(https|lang=en|hl=en|^\d+/\d+/\d+,|^MENU\b", re.I)


def _with_alternatives(units: list[str]) -> list[str]:
    """Attach a lone "OR" / "Note:" line to the text it introduces."""
    merged: list[str] = []
    prefix = ""
    for unit in units:
        if re.fullmatch(r"(?:OR|AND|Note:?)", unit.strip(), re.I):
            prefix = f"{prefix} {unit.strip()}".strip()
            continue
        merged.append(f"{prefix} {unit}".strip())
        prefix = ""
    return merged


def _is_programme_heading(line: str) -> bool:
    return (bool(_PROGRAMME_HEADING_RE.search(line)) and len(line) < 140
            and not _STATEMENT_RE.search(line) and not re.search(r"\d|%|\.$", line))


_QUALIFICATION_RE = re.compile(r"(?i)\b(?:hssc|ssc|intermediate|f\.?sc|matric|marks)\b|\d\s*%")


def _programme_section(body: str, citation: str, fields: Sequence[str]) -> list[Quote]:
    """Admission conditions under the heading of the programme named in the question."""
    lines = [re.sub(r"\s{2,}", " ", ln).strip() for ln in body.splitlines()]
    lines = [ln for ln in lines if ln]
    for start, line in enumerate(lines):
        if not (_is_programme_heading(line) and any(field_pattern(f).search(line) for f in fields)):
            continue
        content = []
        for following in lines[start + 1:]:
            if _is_programme_heading(following) or _FURNITURE_RE.search(following):
                break
            content.append(following)
        units = _with_alternatives(_joined_lines(content))
        # "Required" also occurs in career text, so a qualification must be named as well.
        if any(_CONDITION_RE.search(unit) and _QUALIFICATION_RE.search(unit) for unit in units):
            return [Quote(unit, citation, line) for unit in units[:MAX_SECTION_ITEMS]]
    return []


_SCOPE_RE = re.compile(r"(?i)eligibility.*criteria|admission\s+criteria")
_POSTGRADUATE_RE = re.compile(r"(?i)\b(?:MS|M\.?Phil|PhD|masters?|postgraduate)\b")


def _numbered_items(lines: list[str]) -> list[str]:
    """Join the wrapped lines of "1 ... 2 ..." lists; other text is joined by line length."""
    if not re.match(r"\d\W*\s", lines[0]):
        return _joined_lines(lines)
    items: list[str] = []
    for line in lines:
        if not items or re.match(r"\d\W*\s+[A-Z]", line):
            items.append(line)
        else:
            items[-1] += f" {line}"
    return items


def _text_section(question: str, body: str, citation: str) -> tuple[str, list[str]]:
    """(scope, items) under an "Eligibility" line, with the page title as its scope."""
    lines = [re.sub(r"\s{2,}", " ", ln).strip() for ln in body.splitlines()]
    for index, line in enumerate(lines):
        if not _TEXT_HEADING_RE.match(line):
            continue
        content: list[str] = []
        for following in lines[index + 1:]:
            if not following and content:
                break
            if following:
                content.append(following)
        if not content or printed_after(citation, line, content[0]) is False:
            continue  # the text order does not match the printed page
        scope = line
        for position in range(index - 1, -1, -1):
            if _SCOPE_RE.search(lines[position]):
                scope = lines[position]
                if re.search(r"(?i)\bprogram", lines[position + 1]):
                    scope += f" / {lines[position + 1]}"
                break
        if _POSTGRADUATE_RE.match(scope) and not _POSTGRADUATE_RE.search(question):
            continue  # postgraduate rules do not answer an undergraduate question
        return scope, _numbered_items(content)
    return "", []


def _eligibility_section(
    question: str, body: str, citation: str, subject: list[re.Pattern[str]]
) -> list[Quote]:
    """Conditions under an "Eligibility" heading, if the section is about the subject."""
    heading, units = printed_section(citation, _ELIGIBILITY_HEADING_RE)
    if not units:
        heading, units = _text_section(question, body, citation)
    text = " ".join(units)
    if not units or not _CONDITION_RE.search(text) or not all(p.search(text) for p in subject):
        return []
    if ".txt, " in citation:
        # A web snapshot has table cells and page furniture between its rules.
        units = [unit for unit in units if _CONDITION_RE.search(unit)]
    return [Quote(unit, citation, heading) for unit in units[:MAX_SECTION_ITEMS]]


_GENERIC_WORDS = frozenset({
    "what", "which", "does", "the", "and", "for", "are", "with", "from", "that", "this",
    "your", "about", "tell", "there", "have", "their", "will", "into", "say", "says", "know",
    "please", "cite", "exact", "source", "page", "give", "show", "list", "much", "many",
    "how", "when", "where", "who", "why", "can", "could", "should", "would", "need", "get",
    "explain", "describe", "state", "summarise", "summarize", "university", "universities",
    "prospectus", "evidence", "retrieved", "only", "using", "its", "per", "entry", "test",
    "tests", "eligibility", "eligible", "criteria", "criterion", "requirement", "requirements",
    "required", "require", "minimum", "marks", "aggregate", "admission", "admissions",
    "information", "details", "take", "long", "any", "programme", "programmes", "program",
    "programs", "you", "not", "students", "student", "undergraduate",
    # short subject terms are checked as subject patterns, not as content words
    "net", "nts", "nat", "cbt", "sat", "act", "bba", "mbbs", "fee", "fees",
}) | frozenset(UNIVERSITY_NAME_TERMS)


def _content_words(question: str) -> list[re.Pattern[str]]:
    words = {_stem(w) for w in re.findall(r"[a-z]{3,}", question.lower()) if w not in _GENERIC_WORDS}
    return [re.compile(rf"(?i)\b{re.escape(w)}") for w in sorted(words)]


def _eligibility_quotes(question: str, passages: list[tuple[str, str]]) -> list[Quote]:
    fields = mentioned_fields(question)
    subject = _domain_patterns(_FEE_RE.sub(" ", question), frozenset(UNIVERSITY_NAME_TERMS))
    retrieved = {citation for citation, _ in passages}
    if fields:
        quotes = [Quote(e.text, e.citation, e.label)
                  for entry in _catalog_matches(question, fields)[:1]
                  for e in entry.eligibility if e.citation in retrieved]
        if quotes:
            return quotes
        for texts in (passages, [(c, _page_text(c)) for c in dict(passages)]):
            for citation, body in texts:
                quotes = _programme_section(body, citation, fields)
                if quotes:
                    return quotes
        return []  # conditions of other programmes do not answer this
    for citation, body in passages:
        quotes = _eligibility_section(question, body, citation, subject)
        if quotes:
            return quotes
    words = _content_words(question)
    if not subject and not words:
        return []  # "the eligibility": no test, programme or section to tie it to
    found = []
    for citation, body in passages:
        for unit in passage_sentences(body):
            if (_CONDITION_RE.search(unit) and not _introduces_next(unit)
                    and (_STATEMENT_RE.search(unit) or "%" in unit)
                    and all(p.search(unit) for p in subject)
                    and (subject or any(w.search(unit) for w in words))):
                found.append(Quote(unit, citation))
    return found


# --- Other topics -----------------------------------------------------------------

def _closing_quotes(passages: list[tuple[str, str]]) -> list[Quote]:
    figure = re.compile(r"\d+(?:\.\d+)?\s*%|\b\d{2}\.\d+\b")
    return [Quote(unit, citation) for citation, body in passages
            for unit in passage_sentences(body) if _CLOSING_RE.search(unit) and figure.search(unit)]


def _factual_quotes(question: str, passages: list[tuple[str, str]]) -> list[Quote]:
    """Statements for a non-sensitive question answered without a model.

    A sentence must name every short subject term (NET, CBT, ...) and, when the
    question has other content words, at least one of them.
    """
    subject = _domain_patterns(question, frozenset(UNIVERSITY_NAME_TERMS))
    words = _content_words(question)
    if not subject and not words:
        return []
    counted = re.search(r"(?i)\bhow\s+many\s+(\w+)", question)
    if counted:  # only a sentence that counts the thing asked about is an answer
        subject = [*subject, re.compile(rf"(?i)\d.*\b{re.escape(_stem(counted[1].lower()))}")]
    scored: list[tuple[int, Quote]] = []
    for citation, body in passages:
        for unit in passage_sentences(body):
            hits = sum(bool(w.search(unit)) for w in words)
            if (_STATEMENT_RE.search(unit) and not unit.isupper() and not _introduces_next(unit)
                    and all(p.search(unit) for p in subject) and (hits or not words)):
                scored.append((hits, Quote(_clip(unit, [*words, *subject]), citation)))
    best = max((hits for hits, _ in scored), default=0)
    return [quote for hits, quote in scored if hits >= 0.6 * best]


def _clip(text: str, terms: Sequence[re.Pattern[str]]) -> str:
    """A long run is cut to a window around its first matching term."""
    if len(text) <= MAX_QUOTE_CHARS:
        return text
    starts = [m.start() for m in (t.search(text) for t in terms) if m]
    start = max(0, (min(starts) if starts else 0) - MAX_QUOTE_CHARS // 2)
    end = min(len(text), start + MAX_QUOTE_CHARS)
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


# --- Public entry point ------------------------------------------------------------

def direct_answer(question: str, passages: str) -> Optional[DirectAnswer]:
    """Exact text from verified ``passages`` that answers ``question``, or None.

    ``passages`` is the "Source: [citation]" text returned by the retriever.
    """
    pairs = SOURCE_PASSAGE_RE.findall(passages)
    topics = question_topics(question) if is_sensitive_topic(question) else []
    quotes: list[Quote] = []
    notes: list[str] = []
    missing: list[str] = []
    if topics:
        for topic in topics:
            if topic == "fee":
                found, scope_notes = _fee_answer(question, pairs)
                notes += scope_notes if found else []
            elif topic == "refund":
                found = _statement_quotes(question, pairs, _REFUND_RE)
            elif topic == "payment":
                found = _statement_quotes(question, pairs, _PAY_STATEMENT_RE)
            elif topic == "closing merit":
                found = _closing_quotes(pairs)
            else:
                found = _eligibility_quotes(question, pairs)
            limit = MAX_SECTION_ITEMS if found and found[0].section else MAX_QUOTES
            quotes += list(dict.fromkeys(found))[:limit]
            if not found:
                missing.append(topic)
    else:
        quotes = list(dict.fromkeys(_factual_quotes(question, pairs)))[:MAX_QUOTES]
    if not quotes:
        return None

    lines: list[str] = []
    section = ""
    for quote in quotes:
        if quote.section and quote.section != section:
            lines.append(f'{"" if not lines else chr(10)}From the section "{quote.section}":\n')
        section = quote.section
        lines.append(f'- "{quote.text}" {quote.citation}')
    parts = ["The official documents say:",
             "\n".join(lines)]
    parts += [f"Note: {note}" for note in dict.fromkeys(notes)]
    if missing:
        parts.append(f"No direct evidence was found for: {', '.join(missing)}.")
    return DirectAnswer("\n".join(parts[:2]) + "".join(f"\n\n{p}" for p in parts[2:]),
                        list(dict.fromkeys(q.citation for q in quotes)))
