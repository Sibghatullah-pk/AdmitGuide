"""Programme catalogue built from the verified official facts (phases I4 and I8).

Every entry joins facts from data/official_facts.json: where a programme runs, its
fees, its eligibility rule and, where published, a closing merit. Each part keeps its
own excerpt and [source_file, Page N] citation, because they come from different
documents. At load time every excerpt is checked against the cited page; an entry whose
evidence cannot be found there is dropped, never repaired or guessed.

Rules:
- Fees keep the unit the document uses (per semester, per credit hour, first
  semester). They are never converted to an annual figure, so ``annual_fee_pkr`` is set
  only for a fee the document states per year.
- A fee or closing merit published for one campus is removed when the programme is
  shown at another campus.
- A closing merit is used for ranking only when its source also states the entry test
  behind it and it is the final list. No collected list does, so every published figure
  is information only (``listed_merits``), with the reason it is not compared.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

from src.answers import NOT_COMPARABLE, closing_figure
from src.facts import GAP, Excerpt, Fact, excerpt_on_page, find_facts, normalize_text  # noqa: F401
from src.request_filters import ProgrammeRequest, mentioned_fields
from src.schemas import ProgramRecommendation, StudentProfile
from src.sources import DOCUMENT_DIR
from src.tools import normalize_university

logger = logging.getLogger(__name__)

PDF_DIR = DOCUMENT_DIR

CAMPUS_NOT_STATED = "Campus not stated in the cited source"


@dataclass(frozen=True)
class FeeEvidence:
    amount_pkr: int
    unit: str  # as stated: "per semester", "per credit hour", "first semester", "per year"
    description: str
    excerpt: Excerpt
    campus: Optional[str] = None  # set when the source gives the fee for one campus only
    campus_basis: Optional[Excerpt] = None  # why the campus was inferred, when it was


@dataclass(frozen=True)
class ClosingMeritEvidence:
    value: float  # percentage as published
    excerpt: Excerpt
    campus: Optional[str] = None
    label: str = ""  # cycle and list, for example "Spring 2025 final closing merit"
    text: str = ""  # the figure as printed, with "%" only when the source prints it
    note: str = ""  # why the figure is not compared with the student's aggregate
    campus_basis: Optional[Excerpt] = None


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
    # How each of those cities is shown ("SEECS, Islamabad"), in the same order.
    campus_labels: tuple[str, ...] = ()
    group: str = ""  # "computing", "engineering", "business" or "sciences"
    # Published closing merits that are not comparable (first list, entry test not stated).
    listed_merits: tuple[ClosingMeritEvidence, ...] = ()

    def excerpts(self) -> tuple[Excerpt, ...]:
        found = [self.programme]
        if self.campus_evidence:
            found.append(self.campus_evidence)
        found += [fee.excerpt for fee in self.fees]
        found += list(self.eligibility)
        if self.closing_merit:
            found.append(self.closing_merit.excerpt)
        found += [merit.excerpt for merit in self.listed_merits]
        found += [item.campus_basis for item in (*self.fees, *self.listed_merits) if item.campus_basis]
        return tuple(dict.fromkeys(found))

    def annual_fee_pkr(self) -> Optional[int]:
        """Only a fee the document states per year; other units are never converted."""
        annual = [fee.amount_pkr for fee in self.fees if fee.unit == "per year"]
        return annual[0] if len(annual) == 1 else None


# --- Building entries from facts ------------------------------------------------

_CAMPUS_NOTES = {
    "not stated": "The sources do not name the campus for this programme.",
    "site context": "Campus taken from the university's website structure; see the evidence.",
}


def _campus_basis(fact: Fact) -> Optional[Excerpt]:
    return next((e for e in fact.evidence if e.label.startswith("Campus basis")), None)


def _fees(fact: Fact) -> tuple[FeeEvidence, ...]:
    """PKR tuition amounts of one fee fact, each with the excerpt that states it."""
    found = []
    for amount in fact.values["amounts"]:
        excerpt = next(e for e in fact.evidence if f"{amount['amount']:,}" in e.text)
        details = [fact.category, fact.period, fact.campus and f"{fact.campus} campus"]
        found.append(FeeEvidence(
            amount["amount"], amount["unit"], "tuition, " + ", ".join(d for d in details if d),
            excerpt, fact.campus, _campus_basis(fact)))
    return tuple(found)


def _merits(university: str, name: str) -> list[tuple[Fact, ClosingMeritEvidence]]:
    found = []
    for fact in find_facts("closing_merit", university):
        if name in fact.programmes:
            shift = f" ({fact.values['shift']})" if fact.values.get("shift") else ""
            kind = "final closing merit" if fact.values["list"] == "final" else "first merit list"
            found.append((fact, ClosingMeritEvidence(
                fact.values["percent"], fact.evidence[0], fact.campus,
                f"{fact.period} {kind}{shift}", closing_figure(fact),
                NOT_COMPARABLE[fact.values["list"]], _campus_basis(fact))))
    return found


def _entry(programme: Fact) -> CatalogEntry:
    """One catalogue entry: a programme fact joined with the facts that apply to it."""
    name = programme.programmes[0]
    places = programme.values["places"]
    cities = tuple(p["city"] for p in places if p["city"])
    labels = tuple(p["campus"] for p in places)
    group = programme.group
    fees: list[FeeEvidence] = []
    for fact in find_facts("fee", programme.university):
        if fact.values.get("currency", "PKR") != "PKR" or not fact.covers_group(group):
            continue
        if fact.programmes and name not in fact.programmes:
            continue
        if fact.campus and fact.campus not in cities:
            continue
        fees += _fees(fact)
    merits = _merits(programme.university, name)
    here = [(f, m) for f, m in merits if f.campus in cities]
    comparable = next((m for f, m in here if f.values["list"] == "final" and f.values.get("test")), None)
    listed = tuple(m for _f, m in here if m is not comparable)
    eligibility = [e for fact in find_facts("eligibility", programme.university)
                   if fact.group == group for e in fact.evidence]
    note = _CAMPUS_NOTES.get(programme.campus_status)
    return CatalogEntry(
        university=normalize_university(programme.university),
        program_name=name,
        campus=labels[0] if labels else CAMPUS_NOT_STATED,
        fields=tuple(dict.fromkeys([*mentioned_fields(name), group])),
        programme=programme.evidence[0],
        campus_evidence=programme.evidence[-1] if cities else None,
        fees=tuple(fees),
        eligibility=tuple(eligibility),
        closing_merit=comparable,
        notes=(note,) if note else (),
        campuses=cities,
        campus_labels=labels if cities else (),
        group=group,
        listed_merits=listed,
    )


@lru_cache(maxsize=1)
def build_catalog() -> tuple[CatalogEntry, ...]:
    return tuple(_entry(fact) for fact in find_facts("programme"))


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
    for merit in entry.listed_merits:
        if f"{merit.value:g}" not in merit.excerpt.text:
            problems.append("listed closing merit is not written in its excerpt")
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
    return _verified(build_catalog(), str(PDF_DIR))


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
    if entry.campuses:
        labels = entry.campus_labels or entry.campuses
        return entry.campuses[labels.index(entry.campus)] if entry.campus in labels else None
    if entry.campus == CAMPUS_NOT_STATED:
        return None
    return entry.campus.rsplit(",", 1)[-1].strip()


def entry_cities(entry: CatalogEntry) -> tuple[str, ...]:
    """Every city where the cited evidence offers the programme; empty when not stated."""
    city = campus_city(entry)
    return entry.campuses or ((city,) if city else ())


def _same_city(campus: str, named: set[str]) -> bool:
    """"Faisalabad" matches the campus printed as "Chiniot-Faisalabad"."""
    return campus.casefold() in named or any(p in named for p in campus.casefold().split("-"))


def _placed(entry: CatalogEntry, cities: Sequence[str], keep: bool = True) -> Optional[CatalogEntry]:
    """The entry shown at its first campus inside ``cities`` (outside them if not ``keep``).

    Fees and closing merits published for another campus do not move with it.
    """
    named = {c.strip().casefold() for c in cities}
    for index, city in enumerate(entry_cities(entry)):
        if _same_city(city, named) is keep:
            if not entry.campuses:
                return entry
            merit = entry.closing_merit
            return replace(
                entry,
                campus=entry.campus_labels[index] if entry.campus_labels else city,
                fees=tuple(f for f in entry.fees if f.campus in (None, city)),
                closing_merit=merit if merit and merit.campus in (None, city) else None,
                listed_merits=tuple(m for m in entry.listed_merits if m.campus in (None, city)),
            )
    return None


def coverage_counts(entries: Sequence[CatalogEntry]) -> dict[tuple[str, str], int]:
    """Programmes per (university, city); one programme counts once in every city."""
    counts: dict[tuple[str, str], int] = {}
    for entry in entries:
        for city in entry_cities(entry) or ("campus not stated",):
            counts[(entry.university, city)] = counts.get((entry.university, city), 0) + 1
    return counts


def catalog_cities(entries: Sequence[CatalogEntry]) -> list[str]:
    """Campus cities in the catalogue, the most covered first."""
    totals: dict[str, int] = {}
    for (_university, city), count in coverage_counts(entries).items():
        if city != "campus not stated":
            totals[city] = totals.get(city, 0) + count
    return sorted(totals, key=lambda c: (-totals[c], c))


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
            f"I could not match {named} to a campus city or programme field, so I have not "
            f"listed anything. Campus cities I have: {', '.join(catalog_cities(entries))}. "
            "Please name one of these, or a programme field."
        ]
    notes = [
        f'"{term}" was not applied: it matches no campus city or programme field I have.'
        for term in request.unmatched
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
            names = " and ".join(dict.fromkeys(e.university.replace(" (AU)", "") for e in unknown))
            count = len(unknown)
            notes.append(
                f"{count} matching {names} {'programme is' if count == 1 else 'programmes are'} "
                "left out because the source does not state the campus."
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
        notes.insert(0, _no_match(entries, profile, request))
    return chosen, notes


def _no_match(
    entries: Sequence[CatalogEntry], profile: StudentProfile, request: ProgrammeRequest
) -> str:
    """A short explanation and the nearest real alternative; never the whole catalogue."""
    fields = request.fields or tuple(profile.preferred_fields)
    what = " ".join(part for part in (
        ", ".join(request.universities), ", ".join(fields), "programmes") if part)
    where = f" in {' or '.join(request.cities)}" if request.cities else (
        f" outside {' or '.join(request.excluded_cities)}" if request.excluded_cities else "")
    text = f"I found no verified match for {what}{where} in the official documents I have."
    wanted = {normalize_university(u) for u in request.universities}
    related = [e for e in entries if (not fields or _field_matches(e, fields))
               and (not wanted or e.university in wanted)]
    cities = catalog_cities(related)
    if fields and cities:
        text += f" I do have {', '.join(fields)} at: {', '.join(cities[:6])}."
    elif cities and request.cities:
        text += f" I have programmes there in: {', '.join(cities[:6])}."
    return text + " This does not prove that the university has no such programme."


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
