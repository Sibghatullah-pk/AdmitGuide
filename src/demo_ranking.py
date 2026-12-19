"""Optional ranking demonstration with SYNTHETIC data (phase I5).

Everything in this module is invented for demonstration: the programmes, the
closing merits, the fees and the citation. It exists only to show how the
deterministic ranking (High Chance, Borderline, Reach) works, because no real
document in data/raw_pdfs publishes a historical closing merit.

The counselling agent never imports this module, and the synthetic citation
names a file that does not exist, so these values cannot pass the real catalog
verification or appear in real counselling.
"""

from __future__ import annotations

from src.presentation import ProgrammeCard, card_from_recommendation
from src.schemas import ProgramRecommendation, StudentProfile
from src.tools import assess_programmes

SYNTHETIC_LABEL = "SYNTHETIC DEMO DATA: invented values, not real admission data"
SYNTHETIC_CITATION = "[SYNTHETIC_DEMO_DATA.txt, Page 1]"

# A fixed synthetic student: NUST aggregate 78.75% with the project formula.
SYNTHETIC_PROFILE = StudentProfile(
    matric_obtained=990, matric_total=1100, fsc_obtained=990, fsc_total=1100,
    entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
    max_annual_budget_pkr=500_000,
)

_SYNTHETIC = (
    ("Synthetic programme A", 74.50, 420_000),  # margin +4.25 -> High Chance
    ("Synthetic programme B", 78.20, 610_000),  # margin +0.55 -> Borderline
    ("Synthetic programme C", 83.40, 380_000),  # margin -4.65 -> Reach
)


def synthetic_candidates() -> list[ProgramRecommendation]:
    return [
        ProgramRecommendation(
            university="NUST",
            program_name=f"{name} (demo, not a NUST programme)",
            campus="Synthetic campus",
            calculated_aggregate=0.0,
            historical_closing_merit=merit,
            eligibility_tier="Reach",
            annual_fee_pkr=fee,
            reasoning="Placeholder; recomputed by assess_programmes.",
            citation=SYNTHETIC_CITATION,
        )
        for name, merit, fee in _SYNTHETIC
    ]


def synthetic_ranking_cards(profile: StudentProfile = SYNTHETIC_PROFILE) -> list[ProgrammeCard]:
    """Rank the synthetic candidates with the real deterministic engine."""
    report = assess_programmes(profile, synthetic_candidates())
    return [card_from_recommendation(rec, synthetic=True, budget=profile.max_annual_budget_pkr)
            for rec in report.ranked]
