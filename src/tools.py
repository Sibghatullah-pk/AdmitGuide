"""Deterministic merit calculations and ranking for AdmitGuide.

All arithmetic in this module is plain, deterministic Python. No language model,
API, or network call is ever used to compute merit. Aggregates are computed in
exact rational arithmetic (``fractions.Fraction``) and rounded half-up once.

The formula weights below are the AdmitGuide *project-contract / demo* weights
taken from the branch task specification. They are NOT independently verified
official admission criteria; always confirm against the current official
prospectus of each university.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from typing import get_args

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from src.schemas import (
    EligibilityTier,
    EntryTestType,
    ProgramRecommendation,
    StudentProfile,
)

# Floating-point tolerance used when checking that formula weights sum to 1.
WEIGHT_SUM_TOLERANCE = 1e-9

# Entry-test codes allowed by the shared schema: ("NET", "NU", "NTS_NAT", "AU_CBT").
SCHEMA_ENTRY_TEST_TYPES = frozenset(
    code for arg in get_args(EntryTestType) for code in get_args(arg)
)

# The schema's default fsc_total (1100) is the full-FSc total. A Part-1-only
# profile carrying this value is ambiguous (see calculate_merit).
SCHEMA_FULL_FSC_TOTAL = StudentProfile.model_fields["fsc_total"].default

FORMULA_DISCLAIMER = (
    "Project-contract/demo weights; not verified official admission criteria. "
    "Confirm with the current official prospectus."
)


class MeritValidationError(ValueError):
    """Raised when marks, totals, formulas, or university names are invalid."""


@dataclass(frozen=True, slots=True)
class MeritFormula:
    """Immutable weighting of Matric, FSc, and entry-test percentages.

    Weights are fractions (0.10 == 10%) and must sum to 1.
    ``entry_test_type`` is the single schema test code the formula accepts.
    ``part1_supported`` is True only where the project contract explicitly
    allows FSc Part-1 marks while the full FSc result is awaited.
    """

    university: str
    matric_weight: float
    fsc_weight: float
    entry_test_weight: float
    entry_test_type: str | None = None
    part1_supported: bool = False
    note: str = FORMULA_DISCLAIMER

    def __post_init__(self) -> None:
        if not isinstance(self.university, str) or not self.university.strip():
            raise MeritValidationError("Formula university name must be a non-empty string.")
        if (
            self.entry_test_type is not None
            and self.entry_test_type not in SCHEMA_ENTRY_TEST_TYPES
        ):
            raise MeritValidationError(
                f"{self.university}: entry_test_type {self.entry_test_type!r} "
                "is not a schema EntryTestType."
            )
        if not isinstance(self.part1_supported, bool):
            raise MeritValidationError(f"{self.university}: part1_supported must be a bool.")
        weights = {
            "matric_weight": self.matric_weight,
            "fsc_weight": self.fsc_weight,
            "entry_test_weight": self.entry_test_weight,
        }
        for name, weight in weights.items():
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise MeritValidationError(
                    f"{self.university}: {name} must be a number, got {type(weight).__name__}."
                )
            if not math.isfinite(weight):
                raise MeritValidationError(f"{self.university}: {name} must be finite.")
            if not 0.0 <= weight <= 1.0:
                raise MeritValidationError(
                    f"{self.university}: {name} must be between 0 and 1, got {weight}."
                )
        total = math.fsum(weights.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=WEIGHT_SUM_TOLERANCE):
            raise MeritValidationError(
                f"{self.university}: formula weights must sum to 1, got {total}."
            )


# Canonical university names follow the seeded demo data and UI contract.
NUST = "NUST"
FAST_NUCES = "FAST-NUCES"
COMSATS = "COMSATS"
AIR_UNIVERSITY = "Air University (AU)"

FORMULA_REGISTRY: Mapping[str, MeritFormula] = MappingProxyType(
    {
        # Part-1 support only where the branch contract states it (NUST, AU).
        NUST: MeritFormula(
            NUST, 0.10, 0.15, 0.75, entry_test_type="NET", part1_supported=True
        ),
        FAST_NUCES: MeritFormula(
            FAST_NUCES, 0.10, 0.40, 0.50, entry_test_type="NU", part1_supported=False
        ),
        COMSATS: MeritFormula(
            COMSATS, 0.10, 0.40, 0.50, entry_test_type="NTS_NAT", part1_supported=False
        ),
        AIR_UNIVERSITY: MeritFormula(
            AIR_UNIVERSITY, 0.15, 0.35, 0.50, entry_test_type="AU_CBT", part1_supported=True
        ),
    }
)


def _alias_key(name: str) -> str:
    """Case-fold and collapse hyphens, underscores, and whitespace."""
    return " ".join(name.casefold().replace("-", " ").replace("_", " ").split())


# Only aliases that appear in the repository's docs, data, or contracts.
_UNIVERSITY_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        _alias_key(alias): canonical
        for canonical, aliases in {
            NUST: ("NUST",),
            FAST_NUCES: ("FAST-NUCES", "FAST"),
            COMSATS: ("COMSATS",),
            AIR_UNIVERSITY: (
                "Air University (AU)",
                "Air University (AU Islamabad)",
                "Air University Islamabad",
                "Air University",
                "AU",
            ),
        }.items()
        for alias in aliases
    }
)


def normalize_university(university: str) -> str:
    """Return the canonical registry name for a supported university alias.

    The rejected input is untrusted and is never echoed in the error message.
    """
    if not isinstance(university, str) or not university.strip():
        raise MeritValidationError("University name is required.")
    canonical = _UNIVERSITY_ALIASES.get(_alias_key(university))
    if canonical is None:
        supported = ", ".join(FORMULA_REGISTRY)
        raise MeritValidationError(f"Unsupported university. Supported: {supported}.")
    return canonical


def get_formula(university: str) -> MeritFormula:
    """Look up the deterministic formula for a supported university."""
    return FORMULA_REGISTRY[normalize_university(university)]


def _require_finite_number(value: object, label: str) -> float:
    """Validate that ``value`` is a present, finite int/float and return it as float."""
    if value is None:
        raise MeritValidationError(f"{label} is missing.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MeritValidationError(
            f"{label} must be a number, got {type(value).__name__}."
        )
    if not math.isfinite(value):
        raise MeritValidationError(f"{label} must be a finite number.")
    return float(value)


def _exact(value: float) -> Fraction:
    """Exact rational value of a number as written (shortest float repr).

    ``0.15`` becomes exactly 3/20 rather than the nearest binary double.
    """
    return Fraction(repr(float(value)))


def _exact_percentage(obtained: float | None, total: float | None, label: str) -> Fraction:
    """Validated ``obtained / total * 100`` as an exact fraction."""
    obtained_value = _require_finite_number(obtained, f"{label} obtained")
    total_value = _require_finite_number(total, f"{label} total")
    if total_value <= 0:
        raise MeritValidationError(f"{label} total must be greater than 0.")
    if obtained_value < 0:
        raise MeritValidationError(f"{label} obtained cannot be negative.")
    if obtained_value > total_value:
        raise MeritValidationError(
            f"{label} obtained ({obtained_value:g}) cannot exceed total ({total_value:g})."
        )
    return _exact(obtained_value) / _exact(total_value) * 100


def calculate_percentage(
    obtained: float | None, total: float | None, label: str = "marks"
) -> float:
    """Return ``obtained / total * 100`` after strict validation.

    Missing values are rejected rather than guessed. The result is not rounded
    (beyond float conversion); rounding is applied only to the final aggregate.
    """
    return float(_exact_percentage(obtained, total, label))


def _round_half_up_2dp(value: Fraction) -> float:
    """Round a non-negative exact value half-up to two decimals (63.825 -> 63.83)."""
    cents = math.floor(value * 100 + Fraction(1, 2))
    return float(Fraction(cents, 100))


def calculate_merit(university: str, profile: StudentProfile) -> float:
    """Calculate an aggregate using the configured deterministic formula.

    Steps: resolve the university formula, check the entry-test type, check
    Part-1 handling, convert each mark to an exact validated percentage, take
    the exact weighted sum, and round only the final result half-up to two
    decimals. Raises ``MeritValidationError`` instead of guessing any value.

    Limitation: values that Pydantic already coerced while the profile was
    built (e.g. ``True`` -> ``1.0``, ``"990"`` -> ``990.0``) cannot be detected
    here. The tool wrappers validate raw tool arguments strictly; other callers
    must build profiles with ``StudentProfile.model_validate(data, strict=True)``.
    """
    if not isinstance(profile, StudentProfile):
        raise MeritValidationError("profile must be a StudentProfile.")
    return _merit_for_formula(get_formula(university), profile)


def _merit_for_formula(formula: MeritFormula, profile: StudentProfile) -> float:
    """Core of ``calculate_merit`` for an already-resolved formula."""
    if formula.entry_test_type is None:
        raise MeritValidationError(f"{formula.university}: no entry test is configured.")
    if profile.entry_test_type is None:
        raise MeritValidationError(
            f"Entry test type is missing; {formula.university} requires "
            f"{formula.entry_test_type}."
        )
    if profile.entry_test_type != formula.entry_test_type:
        raise MeritValidationError(
            f"{formula.university} requires entry test {formula.entry_test_type}, "
            f"got {profile.entry_test_type}."
        )

    fsc_label = "FSc"
    if profile.fsc_part1_only:
        if not formula.part1_supported:
            raise MeritValidationError(
                f"FSc Part-1-only calculation is not supported for {formula.university} "
                "in the project contract; full FSc marks are required."
            )
        # Conservative project-level ambiguity rule (not university policy):
        # 1100 is the schema's full-FSc default, so a Part-1 profile carrying it
        # may simply have a defaulted total. Rejecting the value itself also
        # survives serialisation round-trips, unlike model_fields_set checks.
        # No Part-1 total (such as 550) is ever assumed.
        if profile.fsc_total == SCHEMA_FULL_FSC_TOTAL:
            raise MeritValidationError(
                f"FSc Part-1 total is missing or ambiguous: fsc_total is "
                f"{SCHEMA_FULL_FSC_TOTAL:g}, the full-FSc default. Provide the Part-1 "
                "total from the student's Part-1 result."
            )
        fsc_label = "FSc Part-1"

    matric_pct = _exact_percentage(profile.matric_obtained, profile.matric_total, "Matric")
    fsc_pct = _exact_percentage(profile.fsc_obtained, profile.fsc_total, fsc_label)
    test_pct = _exact_percentage(
        profile.entry_test_obtained, profile.entry_test_total, formula.entry_test_type
    )

    aggregate = (
        _exact(formula.matric_weight) * matric_pct
        + _exact(formula.fsc_weight) * fsc_pct
        + _exact(formula.entry_test_weight) * test_pct
    )
    return _round_half_up_2dp(aggregate)


# --- Programme ranking -------------------------------------------------------
#
# Tiers compare the student's aggregate with a *historical* closing merit. They
# are not formal eligibility decisions and not calibrated admission
# probabilities. "Ineligible" is never assigned: no sourced formal-eligibility
# rules (minimum marks, subjects) exist in the project yet.

# Provisional demo heuristic (percentage points); pending team approval.
HISTORICAL_MARGIN_THRESHOLD = Decimal("2.0")

NON_BINDING_DISCLAIMER = (
    "Historical closing merit is past evidence, not a current selection result. "
    "This is non-binding guidance and does not guarantee admission."
)

# Required citation format "[source_file, Page X]". The file name is limited to
# letters, digits, "_", "-" and "." with a .pdf/.txt extension (no spaces, paths
# or free text), and the page is a positive integer. A well-formed citation is
# not proof of authenticity: verifying the source is the RAG/agent layer's job.
CITATION_PATTERN = re.compile(
    r"\[(?P<source>[A-Za-z0-9][A-Za-z0-9_.\-]{0,150}\.(?:pdf|PDF|txt|TXT)), "
    r"Page (?P<page>[1-9][0-9]{0,3})\]"
)

_TIER_ORDER: Mapping[str, int] = MappingProxyType(
    {"High Chance": 0, "Borderline": 1, "Reach": 2}
)

# Budget-fit sort groups: within budget, fee or budget unknown, over budget.
_WITHIN_BUDGET, _BUDGET_UNKNOWN, _OVER_BUDGET = 0, 1, 2


@dataclass(frozen=True, slots=True)
class UnassessedProgramme:
    """A supplied candidate that could not be compared, with the reason why."""

    programme: ProgramRecommendation
    reason: str


@dataclass(frozen=True, slots=True)
class RankingReport:
    """Internal ranking result: tiered programmes plus unassessed ones.

    ``rank_programmes`` / ``recommend_programmes_tool`` return only ``ranked``.
    The agent-facing tool cannot expose ``unassessed`` reasons for a *partially*
    assessed list without an agreed integration change (e.g. a richer return
    type agreed with the agent owner); this limitation is NOT resolved. The tool
    only reports reasons when *no* candidate could be assessed.
    """

    ranked: tuple[ProgramRecommendation, ...]
    unassessed: tuple[UnassessedProgramme, ...]


def _to_decimal(value: float) -> Decimal:
    """Exact decimal form of a float as it is displayed (shortest repr)."""
    return Decimal(repr(float(value)))


def historical_margin(aggregate: float, closing_merit: float) -> Decimal:
    """Return ``aggregate - closing_merit`` in exact decimal arithmetic.

    Float subtraction can misplace exact boundaries (64.1 - 62.1 is
    1.999999999999993 in float), so the comparison uses ``Decimal``.
    """
    return _to_decimal(aggregate) - _to_decimal(closing_merit)


def classify_tier(
    margin: Decimal, threshold: Decimal = HISTORICAL_MARGIN_THRESHOLD
) -> EligibilityTier:
    """Map a historical margin to a comparison tier (never "Ineligible").

    High Chance: margin >= +T; Borderline: -T <= margin < +T; Reach: margin < -T.
    """
    if margin >= threshold:
        return "High Chance"
    if margin >= -threshold:
        return "Borderline"
    return "Reach"


def _validate_threshold(threshold: Decimal) -> Decimal:
    if not isinstance(threshold, Decimal) or not threshold.is_finite() or threshold < 0:
        raise MeritValidationError("threshold must be a finite, non-negative Decimal.")
    return threshold


def is_valid_citation(citation: str) -> bool:
    """True if ``citation`` exactly matches the ``[source_file, Page X]`` format."""
    return isinstance(citation, str) and CITATION_PATTERN.fullmatch(citation) is not None


def _evidence_problems(candidate: ProgramRecommendation) -> list[str]:
    """Reasons the candidate's evidence cannot be used.

    Candidate text is untrusted data: it is never echoed into reasons.
    """
    problems: list[str] = []
    cutoff = candidate.historical_closing_merit
    if cutoff is None:
        problems.append("No historical closing merit was supplied.")
    elif not math.isfinite(cutoff) or not 0.0 <= cutoff <= 100.0:
        problems.append(f"Historical closing merit {cutoff!r} is not a valid percentage.")
    if not candidate.citation.strip():
        problems.append("No source citation was supplied for the programme evidence.")
    elif not is_valid_citation(candidate.citation):
        problems.append(
            "Citation is not in the required [source_file, Page X] format "
            "(file name with .pdf or .txt, positive page number)."
        )
    return problems


def _valid_amount(value: object) -> int | None:
    """Return a usable non-negative PKR amount, or None if absent/invalid."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _budget_fit(fee: int | None, budget: int | None) -> tuple[int, str]:
    """Budget sort group and note. Fees are used as supplied; never converted."""
    if budget is None:
        return _BUDGET_UNKNOWN, ""
    if fee is None:
        return _BUDGET_UNKNOWN, "Annual fee not supplied; budget fit unknown."
    if fee <= budget:
        return _WITHIN_BUDGET, (
            f"Annual fee PKR {fee} is within the stated budget of PKR {budget}."
        )
    return _OVER_BUDGET, (
        f"Annual fee PKR {fee} exceeds the stated budget of PKR {budget}; "
        "ranked lower, not excluded."
    )


def _normalized_preferences(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(v.strip().casefold() for v in values if v.strip())


def _preference_matches(
    candidate: ProgramRecommendation, fields: tuple[str, ...], cities: tuple[str, ...]
) -> tuple[int, str]:
    """Count simple preference matches (0-2) for ordering only.

    Limitation: plain case-insensitive substring matching. "Computer Science"
    matches "BS Computer Science", but abbreviations ("CS") and nearby cities do
    not. Matched text is not echoed back into the reasoning.
    """
    field_match = any(f in candidate.program_name.casefold() for f in fields)
    city_match = any(c in candidate.campus.casefold() for c in cities)
    notes = []
    if field_match:
        notes.append("Matches a preferred field.")
    if city_match:
        notes.append("Matches a preferred city.")
    return int(field_match) + int(city_match), " ".join(notes)


def _content_key(programme: ProgramRecommendation) -> tuple[str, ...]:
    """Total, content-only tie-break key (independent of input order)."""
    return (
        programme.university,
        programme.program_name,
        programme.campus,
        programme.citation,
        programme.model_dump_json(),
    )


def assess_programmes(
    profile: StudentProfile,
    candidate_programs: Sequence[ProgramRecommendation],
    *,
    threshold: Decimal = HISTORICAL_MARGIN_THRESHOLD,
) -> RankingReport:
    """Assess and rank supplied candidates without inventing any data.

    For each candidate the aggregate is recomputed with the ``calculate_merit`` core
    (once per canonical university per call). Incoming ``calculated_aggregate``,
    ``eligibility_tier`` and ``reasoning`` are ignored. Candidates with an
    unsupported university, a missing or invalid cutoff, a missing or malformed
    citation, or student data the university's formula cannot use (missing
    marks, an incompatible entry test, unsupported or ambiguous Part-1) are
    returned as unassessed with explicit reasons. No other test's score is ever
    reused. Candidate text is treated as untrusted data and is not copied into
    reasoning except a citation that matched ``CITATION_PATTERN``. An invalid
    (negative) fee is returned as ``None``. Inputs are never mutated.
    """
    if not isinstance(profile, StudentProfile):
        raise MeritValidationError("profile must be a StudentProfile.")
    threshold = _validate_threshold(threshold)
    candidates = tuple(candidate_programs)
    for candidate in candidates:
        if not isinstance(candidate, ProgramRecommendation):
            raise MeritValidationError("Every candidate must be a ProgramRecommendation.")

    # Per-call caches only (no global state): the profile is fixed for the call.
    canonical_by_name: dict[str, str | None] = {}
    merit_by_university: dict[str, float | str] = {}  # aggregate, or error text
    fields = _normalized_preferences(profile.preferred_fields)
    cities = _normalized_preferences(profile.preferred_cities)
    budget = _valid_amount(profile.max_annual_budget_pkr)
    budget_note = (
        "Stated budget is invalid and was ignored."
        if profile.max_annual_budget_pkr is not None and budget is None
        else ""
    )

    ranked: list[tuple[tuple, ProgramRecommendation]] = []
    unassessed: list[UnassessedProgramme] = []

    for candidate in candidates:
        problems = _evidence_problems(candidate)

        name = candidate.university
        if name not in canonical_by_name:
            try:
                canonical_by_name[name] = normalize_university(name)
            except MeritValidationError:
                canonical_by_name[name] = None
        canonical = canonical_by_name[name]

        merit: float | str | None = None
        if canonical is None:
            problems.append(
                f"Unsupported university. Supported: {', '.join(FORMULA_REGISTRY)}."
            )
        else:
            if canonical not in merit_by_university:
                try:
                    merit_by_university[canonical] = _merit_for_formula(
                        FORMULA_REGISTRY[canonical], profile
                    )
                except MeritValidationError as exc:
                    merit_by_university[canonical] = str(exc)
            merit = merit_by_university[canonical]
            if isinstance(merit, str):
                problems.append(merit)

        if problems or not isinstance(merit, float):
            unassessed.append(UnassessedProgramme(candidate, " ".join(problems)))
            continue

        aggregate = merit
        cutoff = candidate.historical_closing_merit
        margin = historical_margin(aggregate, cutoff)
        tier = classify_tier(margin, threshold)

        fee = _valid_amount(candidate.annual_fee_pkr)
        fee_note = (
            "Supplied annual fee was invalid and has been removed; no valid fee is available."
            if candidate.annual_fee_pkr is not None and fee is None
            else ""
        )
        budget_group, budget_fit_note = _budget_fit(fee, budget)
        preference_count, preference_note = _preference_matches(candidate, fields, cities)

        reasoning = " ".join(
            part
            for part in (
                f"Calculated aggregate {aggregate:.2f}% ({canonical} project-contract/demo "
                f"formula) vs historical closing merit {_to_decimal(cutoff)}% "
                f"{candidate.citation}: margin {margin:+} percentage points.",
                f"{tier} is a historical comparison (threshold +/-{threshold} points, "
                "provisional), not formal eligibility or an admission probability.",
                fee_note,
                budget_note,
                budget_fit_note,
                preference_note,
                NON_BINDING_DISCLAIMER,
            )
            if part
        )
        result = ProgramRecommendation.model_validate(
            {
                **candidate.model_dump(),
                "calculated_aggregate": aggregate,
                "eligibility_tier": tier,
                "annual_fee_pkr": fee,
                "reasoning": reasoning,
            }
        )
        sort_key = (_TIER_ORDER[tier], budget_group, -preference_count, -margin)
        ranked.append((sort_key + _content_key(result), result))

    ranked.sort(key=lambda item: item[0])
    unassessed.sort(key=lambda item: (_content_key(item.programme), item.reason))
    return RankingReport(
        ranked=tuple(result for _, result in ranked),
        unassessed=tuple(unassessed),
    )


def rank_programmes(
    profile: StudentProfile,
    candidate_programs: Sequence[ProgramRecommendation],
) -> list[ProgramRecommendation]:
    """Return candidate programs ordered by fit and eligibility tier.

    Returns only candidates that could be compared with cited historical
    evidence. Unassessed candidates (and their reasons) are available only via
    ``assess_programmes``; this list contract cannot carry them.
    """
    return list(assess_programmes(profile, candidate_programs).ranked)


# --- LangChain tool boundary -------------------------------------------------
#
# Raw tool arguments are validated with Pydantic strict mode, so booleans or
# numeric strings sent by a model (e.g. matric_obtained=True or "990") are
# rejected instead of being silently coerced. The argument JSON schemas are the
# same as those inferred from the original signatures.
#
# Expected validation problems (MeritValidationError) become ToolException with
# an actionable message, and each tool sets ``handle_tool_error = True`` so the
# message reaches the agent as an error ToolMessage instead of crashing the
# graph. Strict-validation failures are reported by LangGraph's ToolNode as
# error ToolMessages. Any other exception (a programming error) propagates.
# With handle_tool_error enabled, a direct ``tool.invoke`` returns the error
# text instead of raising; Python callers wanting exceptions should call
# ``calculate_merit`` / ``assess_programmes`` directly.

_RETRY_HINT = (
    "No value was guessed. Ask the student to provide or correct this information, "
    "then call the tool again."
)

_SUPPORTED_TESTS = "; ".join(
    f"{name} -> {formula.entry_test_type}" for name, formula in FORMULA_REGISTRY.items()
)
_PART1_UNIVERSITIES = " and ".join(
    name for name, formula in FORMULA_REGISTRY.items() if formula.part1_supported
)


def _validate_profile_strictly(value: object) -> object:
    """Validate raw (dict) profile input strictly; pass model instances through.

    An existing StudentProfile instance is accepted as-is: any coercion already
    happened when it was built and cannot be undone here.
    """
    if isinstance(value, Mapping):
        return StudentProfile.model_validate(value, strict=True)
    return value


class _CalculateMeritArgs(BaseModel):
    model_config = ConfigDict(title="calculate_merit_tool")

    university: StrictStr
    profile: StudentProfile

    @field_validator("profile", mode="before")
    @classmethod
    def strict_profile(cls, value: object) -> object:
        return _validate_profile_strictly(value)


class _RecommendProgrammesArgs(BaseModel):
    model_config = ConfigDict(title="recommend_programmes_tool")

    profile: StudentProfile
    candidate_programs: list[ProgramRecommendation]

    @field_validator("profile", mode="before")
    @classmethod
    def strict_profile(cls, value: object) -> object:
        return _validate_profile_strictly(value)

    @field_validator("candidate_programs", mode="before")
    @classmethod
    def strict_candidates(cls, value: object) -> object:
        if isinstance(value, list):
            return [
                ProgramRecommendation.model_validate(item, strict=True)
                if isinstance(item, Mapping)
                else item
                for item in value
            ]
        return value


_CALCULATE_MERIT_DESCRIPTION = (
    "Calculate a student's merit aggregate (0-100, two decimals, half-up) with "
    "deterministic Python. Use it for every merit question; never estimate merit "
    f"yourself. Supported universities and required profile.entry_test_type: "
    f"{_SUPPORTED_TESTS}. Required profile data: matric, FSc and entry-test obtained "
    "and total marks, as numbers. FSc Part-1-only (fsc_part1_only=true) is supported "
    f"only for {_PART1_UNIVERSITIES} and needs the actual Part-1 fsc_total "
    f"({SCHEMA_FULL_FSC_TOTAL:g} is rejected as ambiguous). Weights are "
    "project-contract/demo values, not verified official criteria. The aggregate "
    "does not guarantee admission. Invalid or missing data returns an error that "
    "says what to fix."
)

_RECOMMEND_PROGRAMMES_DESCRIPTION = (
    "Rank only the supplied programme records against their cited historical closing "
    "merit. Never generates programmes, fees, cutoffs or citations. Each candidate "
    f"needs a supported university ({', '.join(FORMULA_REGISTRY)}), a "
    "historical_closing_merit and a citation formatted [source_file, Page X]. The "
    "aggregate is recomputed deterministically. Tiers (High Chance / Borderline / "
    f"Reach, provisional +/-{HISTORICAL_MARGIN_THRESHOLD} point margin) are historical "
    "comparisons, not formal eligibility and not admission guarantees. Budget, city "
    "and field preferences change order only. An empty candidate list returns an "
    "empty list. Candidates that cannot be assessed are omitted; if none can be "
    "assessed, an error lists the reason for each candidate."
)


@tool(args_schema=_CalculateMeritArgs, description=_CALCULATE_MERIT_DESCRIPTION)
def calculate_merit_tool(university: str, profile: StudentProfile) -> float:
    """Calculate a student's merit aggregate with deterministic Python."""
    try:
        return calculate_merit(university, profile)
    except MeritValidationError as exc:
        raise ToolException(f"Merit calculation failed: {exc} {_RETRY_HINT}") from exc


calculate_merit_tool.handle_tool_error = True


def _candidate_label(position: int, programme: ProgramRecommendation) -> str:
    """Identify a candidate without echoing its untrusted free text."""
    try:
        university = normalize_university(programme.university)
    except MeritValidationError:
        university = "unsupported university"
    return f"Candidate {position} ({university})"


@tool(args_schema=_RecommendProgrammesArgs, description=_RECOMMEND_PROGRAMMES_DESCRIPTION)
def recommend_programmes_tool(
    profile: StudentProfile,
    candidate_programs: list[ProgramRecommendation],
) -> list[ProgramRecommendation]:
    """Rank only the supplied programme records against cited historical merit."""
    try:
        report = assess_programmes(profile, candidate_programs)
    except MeritValidationError as exc:
        raise ToolException(f"Programme ranking failed: {exc} {_RETRY_HINT}") from exc
    if candidate_programs and not report.ranked:
        position = {id(c): i for i, c in enumerate(candidate_programs, start=1)}
        reasons = " | ".join(
            f"{_candidate_label(position[id(item.programme)], item.programme)}: {item.reason}"
            for item in report.unassessed
        )
        raise ToolException(
            "None of the supplied programmes could be assessed, so no ranking was "
            f"produced. Reasons: {reasons} {_RETRY_HINT}"
        )
    return list(report.ranked)


recommend_programmes_tool.handle_tool_error = True
