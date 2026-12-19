"""UI presentation model for programme options (phases I5 and I8).

``ProgrammeCard`` is a display adapter. It does not change the shared schema:
ranked options come from ``ProgramRecommendation`` objects, and unassessed
options (no cited historical closing merit) are shown with the assessment
"Not compared" instead of an invented tier. Cards are stored in agent state as
plain dictionaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Sequence

from src.catalog import CatalogEntry, campus_city
from src.schemas import ProgramRecommendation, StudentProfile
from src.answers import eligibility_summary
from src.tools import MeritValidationError, calculate_merit, get_formula

UNASSESSED = "Not compared"
NO_CUTOFF_REASON = (
    "The documents publish no final closing merit for this programme and campus, so no "
    "chance tier is given."
)
_TEST_NAMES = {"NET": "NET", "NU": "NU test", "NTS_NAT": "NTS-NAT", "AU_CBT": "AU CBT"}


@dataclass(frozen=True)
class EvidenceLine:
    label: str
    text: str
    citation: str


@dataclass(frozen=True)
class ProgrammeCard:
    university: str
    programme: str
    campus: str
    assessment: str  # "Not compared", "High Chance", "Borderline" or "Reach"
    assessment_reason: str
    aggregate: str  # "78.75%" or "Not calculated"
    aggregate_note: str
    test_compatibility: str
    test_compatible: Optional[bool]  # None when no test score is saved
    fees: tuple[str, ...]
    budget_status: str
    historical_closing_merit: Optional[str]
    citations: tuple[str, ...]
    evidence: tuple[EvidenceLine, ...] = ()
    notes: tuple[str, ...] = ()
    location_note: str = ""  # set only when a preferred city is known
    synthetic: bool = False
    eligibility: str = ""  # published minimum, and whether the saved marks meet it
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgrammeCard":
        values = dict(data)
        values["evidence"] = tuple(EvidenceLine(**line) for line in values.get("evidence", ()))
        for key in ("fees", "citations", "notes"):
            values[key] = tuple(values.get(key, ()))
        return cls(**values)


def test_status(university: str, profile: StudentProfile) -> tuple[str, Optional[bool]]:
    """Whether the saved entry test is the one this university's merit formula uses."""
    required = get_formula(university).entry_test_type
    needed = _TEST_NAMES.get(required, required)
    article = "an" if needed.startswith("A") else "a"
    saved = profile.entry_test_type
    if saved is None or profile.entry_test_obtained is None:
        return f"Needs {article} {needed} score.", None
    if saved != required:
        return (f"Needs {article} {needed} score; your saved test is {_TEST_NAMES.get(saved, saved)}. "
                "Scores are never reused across tests.", False)
    return f"Compatible: your {needed} score is used.", True


def aggregate_status(
    university: str, profile: StudentProfile, programme: Optional[str] = None
) -> tuple[str, str]:
    """(aggregate, note) with the formula published for ``programme``."""
    try:
        return (f"{calculate_merit(university, profile, programme):.2f}%",
                "Published merit weights.")
    except MeritValidationError as error:
        return "Not calculated", str(error)


def fee_lines(entry: CatalogEntry) -> tuple[str, ...]:
    if not entry.fees:
        return ("Not found in the documents for this programme.",)
    return tuple(f"PKR {fee.amount_pkr:,} {fee.unit} ({fee.description})" for fee in entry.fees)


def budget_status(entry: CatalogEntry, budget: Optional[int]) -> str:
    if budget is None:
        return "No budget saved."
    annual = entry.annual_fee_pkr()
    if annual is None:
        if not entry.fees:
            return "Unknown: no fee found for this programme."
        units = " / ".join(dict.fromkeys(fee.unit for fee in entry.fees))
        return f"Unknown: the fee is stated {units}, not per year, and is not converted."
    return _annual_budget_status(annual, budget)


def _annual_budget_status(annual: int, budget: int) -> str:
    if annual <= budget:
        return f"Within your budget of PKR {budget:,} per year."
    return f"Above your budget of PKR {budget:,} per year (ranked lower, not removed)."


def location_note(entry: CatalogEntry, preferred_cities: Sequence[str]) -> str:
    """How an option relates to the preferred cities; empty without a preference."""
    if not preferred_cities:
        return ""
    city = campus_city(entry)
    if city is None:
        return "Alternative: campus not stated in the source"
    if city.casefold() in {c.strip().casefold() for c in preferred_cities}:
        return f"Preferred city: {city}"
    return f"Alternative: {city}, outside your preferred city"


def not_compared_reason(entry: CatalogEntry) -> str:
    """Why an entry has no chance tier."""
    return entry.listed_merits[0].note if entry.listed_merits else NO_CUTOFF_REASON


def card_from_entry(
    entry: CatalogEntry,
    profile: StudentProfile,
    ranked: Optional[ProgramRecommendation] = None,
    reason: str = NO_CUTOFF_REASON,
) -> ProgrammeCard:
    """A card for one verified catalog entry; ``ranked`` when it was assessed."""
    aggregate, note = aggregate_status(entry.university, profile, entry.program_name)
    compatibility, compatible = test_status(entry.university, profile)
    evidence = tuple(EvidenceLine(e.label, e.text, e.citation) for e in entry.excerpts())
    citations = tuple(dict.fromkeys(e.citation for e in entry.excerpts()))
    if ranked is not None:
        assessment = ranked.eligibility_tier
        assessment_reason = ranked.reasoning
        label = f" ({entry.closing_merit.label})" if entry.closing_merit else ""
        merit = f"{ranked.historical_closing_merit:g}%{label} {ranked.citation}"
    else:
        assessment, assessment_reason = UNASSESSED, reason
        # A published figure is shown as information even when it cannot be compared.
        known = [entry.closing_merit] if entry.closing_merit else list(entry.listed_merits)
        merit = "; ".join(
            f"{m.text or f'{m.value:g}%'} ({m.label})"
            for m in known) or None
    return ProgrammeCard(
        university=entry.university,
        programme=entry.program_name,
        campus=entry.campus,
        assessment=assessment,
        assessment_reason=assessment_reason,
        aggregate=aggregate,
        aggregate_note=note,
        test_compatibility=compatibility,
        test_compatible=compatible,
        fees=fee_lines(entry),
        budget_status=budget_status(entry, profile.max_annual_budget_pkr),
        historical_closing_merit=merit,
        citations=citations,
        evidence=evidence,
        notes=entry.notes,
        eligibility=eligibility_summary(entry.university, entry.group, profile),
        location_note=location_note(entry, profile.preferred_cities),
    )


def card_from_recommendation(
    rec: ProgramRecommendation, *, synthetic: bool = False, budget: Optional[int] = None,
) -> ProgrammeCard:
    """Adapter for a schema recommendation that has no catalog entry behind it."""
    fee = (f"PKR {rec.annual_fee_pkr:,} per year",) if rec.annual_fee_pkr is not None else (
        "Not available",)
    if budget is None:
        budget_text = "No budget saved."
    elif rec.annual_fee_pkr is None:
        budget_text = "Unknown: no annual fee is given."
    else:
        budget_text = _annual_budget_status(rec.annual_fee_pkr, budget)
    return ProgrammeCard(
        university=rec.university,
        programme=rec.program_name,
        campus=rec.campus,
        assessment=rec.eligibility_tier,
        assessment_reason=rec.reasoning,
        aggregate=f"{rec.calculated_aggregate:.2f}%",
        aggregate_note="Published merit weights.",
        test_compatibility="Compatible: the aggregate was calculated with this university's test.",
        test_compatible=True,
        fees=fee,
        budget_status=budget_text,
        historical_closing_merit=(
            f"{rec.historical_closing_merit:g}% {rec.citation}"
            if rec.historical_closing_merit is not None else None
        ),
        citations=(rec.citation,),
        synthetic=synthetic,
    )
