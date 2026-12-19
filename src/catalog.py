"""Source-verified programme catalog and candidate builder (phase I4).

Every catalog entry is copied from the university documents in data/raw_pdfs and
carries verbatim excerpts with [source_file, Page N] citations. At load time
each excerpt is checked against the text of the cited PDF page; an entry whose
evidence cannot be found there is dropped, never repaired or guessed.

Rules:
- No programme, campus, fee or historical closing merit is written here unless
  an excerpt on the cited page states it.
- Fees keep the unit the document uses (per semester, per credit hour, first
  semester). They are never converted to an annual figure, so
  ``annual_fee_pkr`` is set only for a fee the document states per year.
- None of the current documents publishes a historical closing merit, so no
  real entry has one and every real option is reported as unassessed.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from src.request_filters import ProgrammeRequest
from src.schemas import ProgramRecommendation, StudentProfile
from src.tools import CITATION_PATTERN, normalize_university

logger = logging.getLogger(__name__)

PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_pdfs"

# Excerpt pieces separated by this marker must appear on the page in this order,
# each within MAX_GAP normalised characters of the previous one.
GAP = " … "
MAX_GAP = 800  # long enough for a table header and a row further down
CAMPUS_NOT_STATED = "Campus not stated in the cited source"


@dataclass(frozen=True)
class Excerpt:
    """Verbatim text from one page. ``label`` says what the excerpt shows."""

    label: str
    text: str
    citation: str


@dataclass(frozen=True)
class FeeEvidence:
    amount_pkr: int
    unit: str  # as stated: "per semester", "per credit hour", "first semester", "per year"
    description: str
    excerpt: Excerpt


@dataclass(frozen=True)
class ClosingMeritEvidence:
    value: float  # percentage as published
    excerpt: Excerpt


@dataclass(frozen=True)
class CatalogEntry:
    university: str  # canonical name from src.tools.normalize_university
    program_name: str
    campus: str
    fields: tuple[str, ...]  # lower-case subject words used for field matching
    programme: Excerpt  # shows the programme is offered (and the campus, if stated)
    campus_evidence: Optional[Excerpt] = None
    fees: tuple[FeeEvidence, ...] = ()
    eligibility: tuple[Excerpt, ...] = ()
    closing_merit: Optional[ClosingMeritEvidence] = None
    notes: tuple[str, ...] = field(default_factory=tuple)
    # Every city the campus evidence lists for this programme, when there are several.
    campuses: tuple[str, ...] = ()

    def excerpts(self) -> tuple[Excerpt, ...]:
        found = [self.programme]
        if self.campus_evidence:
            found.append(self.campus_evidence)
        found += [fee.excerpt for fee in self.fees]
        found += list(self.eligibility)
        if self.closing_merit:
            found.append(self.closing_merit.excerpt)
        return tuple(found)

    def annual_fee_pkr(self) -> Optional[int]:
        """Only a fee the document states per year; other units are never converted."""
        annual = [fee.amount_pkr for fee in self.fees if fee.unit == "per year"]
        return annual[0] if len(annual) == 1 else None


def _cite(source: str, page: int) -> str:
    return f"[{source}, Page {page}]"


# --- Shared evidence -----------------------------------------------------------

_NUST_FEE = FeeEvidence(
    amount_pkr=216_750,
    unit="per semester",
    description="tuition, Engineering / Computing column, national students, 2026-27",
    excerpt=Excerpt(
        "Fee (national students, 2026-27)",
        "Fee Structure for National Students (In PKR) for the year 2026-27: Engineering / "
        "Computing / Natural Sciences / Applied Sciences/HND" + GAP
        # The second amount of this row (302,950) is printed under another column:
        # "Architecture, Social Sciences & Business Studies".
        + "Tuition Fee (per semester) 216,750",
        _cite("NUST_Fees_2026.pdf", 1),
    ),
)
_NUST_NOTE = (
    "The NUST guide lists academic qualifications per programme group, but the "
    "extracted page layout does not pair them with programmes reliably, so none is quoted."
)
_FAST_FEE = FeeEvidence(
    amount_pkr=12_000,
    unit="per credit hour",
    description="tuition for BBA / BS, academic year 2026-27",
    excerpt=Excerpt(
        "Fee (2026-27)",
        "For the academic year 2026-27 the tuition fee per credit hour applicable to all "
        "batches is as follows: BBA / BS Rs. 12,000",
        _cite("FAST_Fees_2026.pdf", 1),
    ),
)
_FAST_ELIGIBILITY = (
    Excerpt(
        "Eligibility (BS computing)",
        "SSC (Matric) or an equivalent examination 60% minimum marks 2 HSSC (FSc) or an "
        "equivalent examination 50% minimum marks 3 Courses studied at HSSC or equivalent "
        "level Mathematics",
        _cite("FAST_Prospectus_2026.pdf", 2),
    ),
    Excerpt(
        "Admission test options",
        "Applicants must select only one out of the three admission test options FAST-NUCES "
        "SAT NTS NAT-IE, NAT-ICS",
        _cite("FAST_Prospectus_2026.pdf", 2),
    ),
)
_COMSATS_ELIGIBILITY = (
    Excerpt(
        "Entry requirements",
        "At least 50% marks in Intermediae (HSSC) examination with Mathematics or equivalent "
        "qualification, with Mathematics, certified by IBCC",
        _cite("COMSATS_Prospectus_2026.pdf", 26),
    ),
    Excerpt("Entry test", "Valid NTS test score as per CUI policy",
            _cite("COMSATS_Prospectus_2026.pdf", 26)),
)
_AU_TABLE_HEADER = (
    "Fee Structure Fall 2026 Faculty-Wise Programs Tuition Fee Per Cr.Hr. (Rs.) "
    "1st Semester Credit Hours Tuition Fee 1st Semester (Rs.)"
)
_AU_CAMPUS = Excerpt("Campus (fee page footer)", "Air University Karachi Campus, Pakistan.",
                     _cite("AU_Fees_2026.pdf", 2))


def _au_fees(row: str, per_credit_hour: int, first_semester: int) -> tuple[FeeEvidence, ...]:
    excerpt = Excerpt("Fee (Fall 2026, Karachi campus fee page)",
                      _AU_TABLE_HEADER + GAP + row, _cite("AU_Fees_2026.pdf", 1))
    return (
        FeeEvidence(per_credit_hour, "per credit hour", "tuition, Fall 2026", excerpt),
        FeeEvidence(first_semester, "first semester", "tuition for the 1st semester, Fall 2026",
                    excerpt),
    )


_AU_NOTE = (
    "The Air University fee page is the Karachi Campus page; its fees are not "
    "evidence for other campuses."
)


# --- Catalog -------------------------------------------------------------------

CATALOG: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        university="NUST",
        program_name="BS Computer Science",
        campus="School of Electrical Engineering & Computer Science (SEECS), Islamabad",
        fields=("computer science", "computing", "cs"),
        programme=Excerpt(
            "Programme and school",
            "School of Electrical Engineering & Computer Science (SEECS), Islamabad"
            + GAP + "BS Computer Science, BS Data Science",
            _cite("NUST_Prospectus_2025.pdf", 2),
        ),
        fees=(_NUST_FEE,),
        notes=(_NUST_NOTE,),
    ),
    CatalogEntry(
        university="NUST",
        program_name="BS Data Science",
        campus="School of Electrical Engineering & Computer Science (SEECS), Islamabad",
        fields=("data science", "computing"),
        programme=Excerpt(
            "Programme and school",
            "School of Electrical Engineering & Computer Science (SEECS), Islamabad"
            + GAP + "BS Computer Science, BS Data Science",
            _cite("NUST_Prospectus_2025.pdf", 2),
        ),
        fees=(_NUST_FEE,),
        notes=(_NUST_NOTE,),
    ),
    *(
        CatalogEntry(
            university="FAST-NUCES",
            program_name=f"Bachelor of Science ({name})",
            campus=CAMPUS_NOT_STATED,
            fields=fields,
            programme=Excerpt("Programme", f"Bachelor of Science ({name})",
                              _cite("FAST_Prospectus_2026.pdf", 2)),
            fees=(_FAST_FEE,),
            eligibility=_FAST_ELIGIBILITY,
            notes=(
                "The FAST prospectus says computing programmes run in five cities but "
                "does not list the campus for each programme.",
                "The FAST document accepts the FAST-NUCES test, SAT or NTS NAT-IE/NAT-ICS; "
                "the project merit formula for FAST-NUCES supports only the NU test.",
            ),
        )
        for name, fields in (
            ("Computer Science", ("computer science", "computing", "cs")),
            ("Software Engineering", ("software engineering", "computing", "se")),
            ("Artificial Intelligence", ("artificial intelligence", "computing", "ai")),
            ("Data Science", ("data science", "computing")),
        )
    ),
    CatalogEntry(
        university="COMSATS",
        program_name="Bachelor of Science in Computer Science: BS (CS)",
        campus="Islamabad",
        fields=("computer science", "computing", "cs"),
        programme=Excerpt("Programme", "Bachelor of Science in Computer Science: BS (CS)",
                          _cite("COMSATS_Prospectus_2026.pdf", 26)),
        campus_evidence=Excerpt(
            "Offering campuses",
            "Offering Campus(es): Islamabad, Abbottabad, Wah, Lahore, Attock, Sahiwal & Vehari",
            _cite("COMSATS_Prospectus_2026.pdf", 26),
        ),
        eligibility=_COMSATS_ELIGIBILITY,
        notes=(
            "The offering-campus cell printed under BS (CS) lists all the campuses quoted "
            "above; the campus shown is one of them.",
            "The COMSATS fee schedule lists amounts without readable programme names, "
            "so no fee is matched to this programme.",
        ),
        campuses=("Islamabad", "Abbottabad", "Wah", "Lahore", "Attock", "Sahiwal", "Vehari"),
    ),
    *(
        CatalogEntry(
            university="Air University (AU)",
            program_name=name,
            campus="Karachi",
            fields=fields,
            programme=Excerpt("Programme (Karachi campus fee page)", row,
                              _cite("AU_Fees_2026.pdf", 1)),
            campus_evidence=_AU_CAMPUS,
            fees=_au_fees(row, per_hour, first),
            notes=(_AU_NOTE,),
        )
        for name, fields, row, per_hour, first in (
            ("BS Computer Science", ("computer science", "computing", "cs"),
             "BS Computer Science 9,150 16 146,400", 9_150, 146_400),
            ("BS Data Science", ("data science", "computing"),
             "BS Data Science 9,150 17 155,550", 9_150, 155_550),
            ("BS Artificial Intelligence", ("artificial intelligence", "computing", "ai"),
             "BS Artificial Intelligence 9,150 17 155,550", 9_150, 155_550),
            ("BBA (Hons)", ("business administration", "business", "bba", "management"),
             "BBA (Hons) 7,650 17 130,050", 7_650, 130_050),
        )
    ),
)


# --- Verification against the cited PDF pages ---------------------------------

def normalize_text(text: str) -> str:
    """Fold PDF extraction noise: ligatures, broken glyphs, case and whitespace."""
    text = unicodedata.normalize("NFKC", text).replace("\ufffd", "")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", text).strip().casefold()


@lru_cache(maxsize=64)
def _page_text(source: str, page: int, pdf_dir: str) -> Optional[str]:
    path = Path(pdf_dir) / source
    if not path.is_file():
        return None
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if not 1 <= page <= len(reader.pages):
            return None
        return normalize_text(reader.pages[page - 1].extract_text() or "")
    except Exception:  # an unreadable file is missing evidence, never an answer
        logger.warning("Could not read %s page %s for catalog verification.", source, page)
        return None


def excerpt_on_page(excerpt: Excerpt, pdf_dir: Path = PDF_DIR) -> bool:
    """True when every piece of ``excerpt`` appears, in order, on the cited page."""
    match = CITATION_PATTERN.fullmatch(excerpt.citation)
    if match is None:
        return False
    page_text = _page_text(match["source"], int(match["page"]), str(pdf_dir))
    if not page_text:
        return False
    position = 0
    for index, piece in enumerate(normalize_text(excerpt.text).split(normalize_text(GAP))):
        piece = piece.strip()
        found = page_text.find(piece, position)
        if found < 0 or (index and found - position > MAX_GAP):
            return False
        position = found + len(piece)
    return True


def entry_problems(entry: CatalogEntry, pdf_dir: Path = PDF_DIR) -> list[str]:
    """Reasons an entry cannot be used; empty when all its evidence is on its pages."""
    problems = []
    try:
        if normalize_university(entry.university) != entry.university:
            problems.append("university is not in canonical form")
    except ValueError:
        problems.append("unsupported university")
    for excerpt in entry.excerpts():
        if not excerpt_on_page(excerpt, pdf_dir):
            problems.append(f"excerpt not found on {excerpt.citation}: {excerpt.label}")
    for city in entry.campuses:
        if entry.campus_evidence is None or city not in entry.campus_evidence.text:
            problems.append(f"campus {city} is not written in the campus evidence")
    for fee in entry.fees:
        if f"{fee.amount_pkr:,}" not in fee.excerpt.text:
            problems.append(f"fee amount {fee.amount_pkr} is not written in its excerpt")
    if entry.closing_merit is not None:
        value = entry.closing_merit.value
        if not 0 <= value <= 100 or f"{value:g}" not in entry.closing_merit.excerpt.text:
            problems.append("closing merit is not written in its excerpt")
    return problems


@lru_cache(maxsize=4)
def _verified(entries: tuple[CatalogEntry, ...], pdf_dir: str) -> tuple[CatalogEntry, ...]:
    kept = []
    for entry in entries:
        problems = entry_problems(entry, Path(pdf_dir))
        if problems:
            logger.warning("Catalog entry dropped (%s, %s): %s", entry.university,
                           entry.program_name, "; ".join(problems))
        else:
            kept.append(entry)
    return tuple(kept)


def verified_catalog() -> tuple[CatalogEntry, ...]:
    """The catalog entries whose evidence was found on the cited pages."""
    return _verified(CATALOG, str(PDF_DIR))


# --- Candidate builder -----------------------------------------------------------

def _field_matches(entry: CatalogEntry, preferred: Sequence[str]) -> bool:
    """A preferred field is one of the entry's fields or whole words of its name."""
    wanted = [p.strip().casefold() for p in preferred if p.strip()]
    name = entry.program_name.casefold()
    return any(
        w in entry.fields or re.search(rf"(?<!\w){re.escape(w)}(?!\w)", name) for w in wanted
    )


def campus_city(entry: CatalogEntry) -> Optional[str]:
    """City of the verified campus ("SEECS, Islamabad" -> "Islamabad"), None when not stated."""
    if entry.campus == CAMPUS_NOT_STATED:
        return None
    return entry.campus.rsplit(",", 1)[-1].strip()


def entry_cities(entry: CatalogEntry) -> tuple[str, ...]:
    """Every city where the cited evidence offers the programme; empty when not stated."""
    city = campus_city(entry)
    return entry.campuses or ((city,) if city else ())


def _placed(entry: CatalogEntry, cities: Sequence[str], keep: bool = True) -> Optional[CatalogEntry]:
    """The entry shown at its first campus inside ``cities`` (outside them if not ``keep``)."""
    named = {c.strip().casefold() for c in cities}
    for city in entry_cities(entry):
        if (city.casefold() in named) is keep:
            return replace(entry, campus=city) if entry.campuses else entry
    return None


def catalog_coverage(entries: Sequence[CatalogEntry]) -> str:
    """What the catalog holds per university and campus, for "no match" answers."""
    counts: dict[tuple[str, str], int] = {}
    for entry in entries:
        key = (entry.university, "/".join(entry_cities(entry)) or "campus not stated in the source")
        counts[key] = counts.get(key, 0) + 1
    return "; ".join(f"{university}, {city}: {count}" for (university, city), count in counts.items())


def select_entries(
    entries: Sequence[CatalogEntry],
    profile: StudentProfile,
    request: ProgrammeRequest = ProgrammeRequest(),
) -> tuple[list[CatalogEntry], list[str]]:
    """Entries that pass every explicit filter of the request, together.

    Returns (entries, notes). Universities, fields and campuses named in the request
    are combined. A field named in the request replaces the saved field preference.
    An entry whose campus the source does not state never passes a campus filter,
    "in X" or "not in X", because no document shows where it is. A term that matches
    no known city or field stops the listing with an explanation. Saved cities and
    the budget only change order later.
    """
    if request.unrecognized:
        named = ", ".join(f'"{term}"' for term in request.unrecognized)
        return [], [
            f"I could not match {named} to a campus city or programme field in the verified "
            "catalog, so I am not listing programmes from elsewhere. If it is a city, no "
            "collected document confirms a campus there. The catalog currently holds: "
            f"{catalog_coverage(entries)}. This is a limit of the collected documents. "
            "Please name one of these cities, or a programme field."
        ]
    notes = [
        f'"{term}" was not applied: it matches no campus city or programme field in the '
        "verified catalog." for term in request.unmatched
    ]
    wanted = {normalize_university(u) for u in request.universities}
    unwanted = {normalize_university(u) for u in request.excluded_universities}
    chosen = [e for e in entries
              if (not wanted or e.university in wanted) and e.university not in unwanted]
    fields = request.fields or tuple(profile.preferred_fields)
    if fields:
        chosen = [e for e in chosen if _field_matches(e, fields)]
    if request.cities or request.excluded_cities:
        unknown = [e for e in chosen if not entry_cities(e)]
        chosen = [e for e in chosen if entry_cities(e)]
        if unknown:
            names = ", ".join(dict.fromkeys(e.university for e in unknown))
            count = len(unknown)
            notes.append(
                f"{count} matching {names} {'programme is' if count == 1 else 'programmes are'} "
                "left out because the cited source does not state the campus."
            )
    if request.excluded_cities:
        chosen = [placed for e in chosen
                  if (placed := _placed(e, request.excluded_cities, keep=False))]
    if request.cities:
        allowed = [c for c in request.cities if c not in request.excluded_cities]
        chosen = [placed for e in chosen if (placed := _placed(e, allowed))]
    else:
        # A programme offered in several cities is shown at a preferred one when possible.
        chosen = [_placed(e, [c for c in profile.preferred_cities
                              if c not in request.excluded_cities]) or e for e in chosen]
    if not chosen:
        filters = [
            f"{label} {', '.join(values)}" for label, values in (
                ("university", request.universities),
                ("field", request.fields),
                ("campus", request.cities),
                ("not in", request.excluded_cities),
            ) if values
        ]
        if not request.fields and profile.preferred_fields:
            filters.insert(0, f"your preferred field ({', '.join(profile.preferred_fields)})")
        notes.insert(0, (
            f"No programme in the verified catalog matches {'; '.join(filters)}. "
            f"The catalog currently holds: {catalog_coverage(entries)}. This is a limit of the "
            "collected documents; it does not show that the university has no such programme."
        ) if filters else "The verified catalog has no programme for this request.")
    return chosen, notes


def to_candidate(entry: CatalogEntry) -> ProgramRecommendation:
    """A ranking candidate built only from verified catalog evidence.

    ``calculated_aggregate``, ``eligibility_tier`` and ``reasoning`` are
    placeholders; assess_programmes recomputes all three and never reads them.
    The citation is the closing-merit citation when one exists, otherwise the
    programme citation.
    """
    merit = entry.closing_merit
    return ProgramRecommendation(
        university=entry.university,
        program_name=entry.program_name,
        campus=entry.campus,
        calculated_aggregate=0.0,
        historical_closing_merit=merit.value if merit else None,
        eligibility_tier="Reach",
        annual_fee_pkr=entry.annual_fee_pkr(),
        reasoning="Placeholder; recomputed by assess_programmes.",
        citation=merit.excerpt.citation if merit else entry.programme.citation,
    )


def entry_key(entry: CatalogEntry) -> tuple[str, str, str]:
    return (entry.university, entry.program_name, entry.campus)
