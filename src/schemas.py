"""Immutable shared Pydantic v2 contracts for AdmitGuide."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


EntryTestType = Optional[Literal["NET", "NU", "NTS_NAT", "AU_CBT"]]
EligibilityTier = Literal["High Chance", "Borderline", "Reach", "Ineligible"]


class StudentProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    matric_obtained: Optional[float] = None
    matric_total: float = 1100.0
    fsc_obtained: Optional[float] = None
    fsc_total: float = 1100.0
    fsc_part1_only: bool = False
    entry_test_type: EntryTestType = None
    entry_test_obtained: Optional[float] = None
    entry_test_total: Optional[float] = None
    preferred_fields: list[str] = Field(default_factory=list)
    preferred_cities: list[str] = Field(default_factory=list)
    max_annual_budget_pkr: Optional[int] = None


class RetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    found: bool
    answer_context: str
    citations: list[str] = Field(default_factory=list)


class ProgramRecommendation(BaseModel):
    model_config = ConfigDict(frozen=True)

    university: str
    program_name: str
    campus: str
    calculated_aggregate: float
    historical_closing_merit: Optional[float] = None
    eligibility_tier: EligibilityTier
    annual_fee_pkr: Optional[int] = None
    reasoning: str
    citation: str


class CounselorResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    reply_markdown: str
    updated_profile: StudentProfile
    recommendations: list[ProgramRecommendation] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    safety_disclaimer_attached: bool = True
