"""Typed starter for deterministic merit calculations and ranking."""

from collections.abc import Sequence

from langchain_core.tools import tool

from src.schemas import ProgramRecommendation, StudentProfile


def calculate_merit(university: str, profile: StudentProfile) -> float:
    """Calculate an aggregate using the configured deterministic formula."""
    raise NotImplementedError("Implement validated university formula registry.")


def rank_programmes(
    profile: StudentProfile,
    candidate_programs: Sequence[ProgramRecommendation],
) -> list[ProgramRecommendation]:
    """Return candidate programs ordered by fit and eligibility tier."""
    raise NotImplementedError("Implement deterministic candidate ranking.")


@tool
def calculate_merit_tool(university: str, profile: StudentProfile) -> float:
    """Calculate the student's aggregate using deterministic Python math."""
    return calculate_merit(university, profile)


@tool
def recommend_programmes_tool(
    profile: StudentProfile,
    candidate_programs: list[ProgramRecommendation],
) -> list[ProgramRecommendation]:
    """Rank supplied program records without generating unsupported programs."""
    return rank_programmes(profile, candidate_programs)
