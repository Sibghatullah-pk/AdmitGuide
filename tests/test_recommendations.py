"""Phase I4 tests: source-verified programme catalog and recommendations.

Real-catalog tests check the entries against the PDFs in data/raw_pdfs. Ranking
tests need historical closing merits, which no current document publishes, so
they inject FIXTURE entries into the agent only (never into src.catalog.CATALOG).
Fixture values are test data, not prospectus facts.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import src.agent as agent
import src.catalog as catalog
import tests.eval_suite as eval_suite
from src.agent import run_counselor_turn
from src.catalog import CatalogEntry, ClosingMeritEvidence, Excerpt, FeeEvidence
from src.safety import implies_admission_promise
from src.schemas import StudentProfile
from src.tools import calculate_merit

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")
NET_PROFILE = StudentProfile(
    matric_obtained=990, matric_total=1100, fsc_obtained=990, fsc_total=1100,
    entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
)  # NUST aggregate 78.75
TIER_WORDS = ("High Chance", "Borderline", "Reach", "Ineligible")
PROMISE_WORDS = ("guaranteed", "you will get", "assured", "certain to")


def _ask(message: str, profile: StudentProfile | None = None, thread: str | None = None):
    return run_counselor_turn(message, thread or f"rec-{uuid4().hex}", profile=profile)


# --- Real catalog -----------------------------------------------------------------

def test_every_real_catalog_entry_is_found_on_its_cited_pages():
    problems = {(e.university, e.program_name): catalog.entry_problems(e) for e in catalog.CATALOG}
    assert {k: v for k, v in problems.items() if v} == {}
    assert len(catalog.verified_catalog()) == len(catalog.CATALOG)


def test_real_catalog_has_no_closing_merit_and_never_converts_fee_units():
    for entry in catalog.verified_catalog():
        assert entry.closing_merit is None
        assert all(fee.unit != "per year" for fee in entry.fees)
        assert entry.annual_fee_pkr() is None
        candidate = catalog.to_candidate(entry)
        assert candidate.historical_closing_merit is None
        assert candidate.annual_fee_pkr is None
        assert candidate.citation == entry.programme.citation


def test_real_catalog_citations_are_real_document_pages():
    for entry in catalog.verified_catalog():
        for excerpt in entry.excerpts():
            assert eval_suite.citation_matches_source_document(excerpt.citation)


def _first(university: str) -> CatalogEntry:
    return next(e for e in catalog.CATALOG if e.university == university)


@pytest.mark.parametrize("change", [
    # an invented amount, a wrong page and an invented closing merit
    lambda e: dataclasses.replace(e, fees=(dataclasses.replace(
        e.fees[0], excerpt=dataclasses.replace(
            e.fees[0].excerpt, text=e.fees[0].excerpt.text.replace("216,750", "116,750"))),)),
    lambda e: dataclasses.replace(e, programme=dataclasses.replace(
        e.programme, citation="[NUST_Prospectus_2025.pdf, Page 1]")),
    lambda e: dataclasses.replace(e, closing_merit=ClosingMeritEvidence(
        77.5, Excerpt("Closing merit", "Closing merit 77.5%", "[NUST_Fees_2026.pdf, Page 1]"))),
    lambda e: dataclasses.replace(e, fees=(dataclasses.replace(e.fees[0], amount_pkr=200_000),)),
    lambda e: dataclasses.replace(e, university="National University of Sciences"),
])
def test_tampered_entries_fail_verification(change):
    entry = change(_first("NUST"))
    assert catalog.entry_problems(entry)
    assert catalog._verified((entry,), str(catalog.PDF_DIR)) == ()


def test_missing_source_pdf_drops_the_entry(tmp_path):
    assert catalog.entry_problems(_first("NUST"), tmp_path)


# --- Recommendations from the real catalog ----------------------------------------

def test_real_options_are_unassessed_with_citations_and_no_tier():
    profile = NET_PROFILE.model_copy(update={"preferred_fields": ["Computer Science"]})
    response = _ask("Which programmes should I apply to?", profile)
    reply = response.reply_markdown
    assert response.recommendations == []
    assert "Unassessed options. No historical closing merit is published" in reply
    assert not any(word in reply for word in TIER_WORDS)
    assert "NUST: 78.75%" in reply
    assert response.citations
    assert all(eval_suite.citation_matches_source_document(c) for c in response.citations)
    for entry in catalog.verified_catalog():
        if "computer science" in entry.fields:
            assert f"{entry.university}, {entry.program_name}" in reply
    assert not implies_admission_promise(reply)
    assert response.safety_disclaimer_attached


def test_incompatible_tests_are_explained_and_requested():
    response = _ask("Recommend programmes for me.", NET_PROFILE)
    reply = response.reply_markdown
    assert "FAST-NUCES: not calculated. FAST-NUCES requires entry test NU, got NET." in reply
    assert "your NU test score (obtained and total) for FAST-NUCES" in reply
    assert "your NTS-NAT score (obtained and total) for COMSATS" in reply
    assert f"NUST: {calculate_merit('NUST', NET_PROFILE):.2f}%" in reply


def test_missing_marks_are_requested_and_options_still_listed():
    response = _ask("Recommend programmes for me.", StudentProfile())
    assert "please share your Matric and FSc marks" in response.reply_markdown
    assert "Unassessed options" in response.reply_markdown
    assert response.recommendations == []


def test_field_preference_filters_and_unmatched_field_is_reported():
    business = _ask("Recommend programmes for me.",
                    NET_PROFILE.model_copy(update={"preferred_fields": ["Business"]}))
    assert "Air University (AU), BBA (Hons) (Karachi)" in business.reply_markdown
    assert "Computer Science (" not in business.reply_markdown
    medicine = _ask("Recommend programmes for me.",
                    NET_PROFILE.model_copy(update={"preferred_fields": ["Medicine"]}))
    assert "No programme in the verified catalog matches your preferred field (Medicine)" \
        in medicine.reply_markdown
    assert medicine.citations == [] and medicine.recommendations == []


def test_named_university_limits_the_options():
    response = _ask("Recommend FAST programmes for me.", NET_PROFILE)
    listed = [line for line in response.reply_markdown.splitlines() if line[:2] in {"1.", "2.", "3.", "4.", "5."}]
    assert listed and all("FAST-NUCES" in line for line in listed)
    assert all(c.startswith("[FAST_") for c in response.citations)


def test_city_preference_changes_order_only():
    base = _ask("Recommend programmes for me.",
                NET_PROFILE.model_copy(update={"preferred_fields": ["Computer Science"]}))
    karachi = _ask("Recommend programmes for me.", NET_PROFILE.model_copy(
        update={"preferred_fields": ["Computer Science"], "preferred_cities": ["Karachi"]}))
    first = next(l for l in karachi.reply_markdown.splitlines() if l.startswith("1."))
    assert "(Karachi)" in first
    assert sorted(base.citations) == sorted(karachi.citations)


def test_budget_with_non_annual_fees_is_unknown_not_converted():
    profile = NET_PROFILE.model_copy(update={"max_annual_budget_pkr": 300_000,
                                             "preferred_fields": ["Computer Science"]})
    reply = _ask("Recommend programmes for me.", profile).reply_markdown
    assert "Fee: PKR 216,750 per semester" in reply
    assert "Fee: PKR 12,000 per credit hour" in reply
    assert "Budget fit unknown: the fee is stated per semester, not per year" in reply
    assert "433,500" not in reply  # 2 x 216,750 would be an invented annual figure
    assert "Fee: not found in the documents for this programme." in reply  # COMSATS


def test_llm_candidate_data_cannot_bypass_source_verification(monkeypatch):
    invented = {
        "university": "NUST", "program_name": "BS Underwater Robotics", "campus": "Gilgit",
        "calculated_aggregate": 99.0, "historical_closing_merit": 50.0,
        "eligibility_tier": "High Chance", "annual_fee_pkr": 1000,
        "reasoning": "Guaranteed seat.", "citation": "[NUST_Fees_2026.pdf, Page 1]",
    }

    class _LLM:
        def bind_tools(self, _tools):
            return self

        def with_structured_output(self, _schema):
            return self

        def invoke(self, _messages):
            return AIMessage(content="", tool_calls=[{
                "name": "recommend_programmes_tool", "id": "r1", "type": "tool_call",
                "args": {"profile": {**NET_PROFILE.model_dump(), "entry_test_obtained": 199},
                         "candidate_programs": [invented]},
            }])

    monkeypatch.setattr(agent, "LLM", _LLM())
    response = _ask("What would suit someone like me?", NET_PROFILE)
    assert response.recommendations == []
    assert "Underwater" not in response.reply_markdown
    assert "Gilgit" not in response.reply_markdown
    assert "NUST: 78.75%" in response.reply_markdown  # the saved profile, not 199/200


def test_non_recommendation_turn_clears_recommendations(monkeypatch):
    monkeypatch.setattr(agent, "verified_catalog", lambda: _fixture_catalog())
    thread = f"rec-{uuid4().hex}"
    first = _ask("Recommend programmes for me.", NET_PROFILE, thread)
    second = _ask("Calculate my NUST aggregate.", None, thread)
    assert first.recommendations and second.recommendations == []


# --- Ranking with FIXTURE closing merits ---------------------------------------------

def _fixture(program: str, merit: float, *, university: str = "NUST", campus: str = "Islamabad",
             annual_fee: int | None = None, fields=("computing",)) -> CatalogEntry:
    citation = "[FIXTURE_Cutoffs_2026.pdf, Page 1]"
    fees = ()
    if annual_fee is not None:
        fees = (FeeEvidence(annual_fee, "per year", "FIXTURE fee",
                            Excerpt("Fee", f"{program} PKR {annual_fee:,} per year", citation)),)
    return CatalogEntry(
        university=university, program_name=program, campus=campus, fields=fields,
        programme=Excerpt("Programme", program, citation),
        fees=fees,
        closing_merit=ClosingMeritEvidence(
            merit, Excerpt("Closing merit", f"{program} closing merit {merit:g}%", citation)),
    )


def _fixture_catalog() -> tuple[CatalogEntry, ...]:
    return (
        _fixture("FIXTURE Reach Programme", 85.0),
        _fixture("FIXTURE Borderline Programme", 78.0),
        _fixture("FIXTURE High Programme Over Budget", 70.0, annual_fee=900_000),
        _fixture("FIXTURE High Programme Within Budget", 72.0, annual_fee=200_000),
        _fixture("FIXTURE FAST Programme", 60.0, university="FAST-NUCES"),
    )


def test_fixture_entries_never_pass_real_verification():
    assert all(catalog.entry_problems(e) for e in _fixture_catalog())
    assert not set(_fixture_catalog()) & set(catalog.verified_catalog())


def test_ranking_order_tiers_budget_and_compatible_tests(monkeypatch):
    monkeypatch.setattr(agent, "verified_catalog", lambda: _fixture_catalog())
    profile = NET_PROFILE.model_copy(update={"max_annual_budget_pkr": 300_000})
    response = _ask("Recommend programmes for me.", profile)
    names = [r.program_name for r in response.recommendations]
    assert names == [
        "FIXTURE High Programme Within Budget",
        "FIXTURE High Programme Over Budget",
        "FIXTURE Borderline Programme",
        "FIXTURE Reach Programme",
    ]
    tiers = [r.eligibility_tier for r in response.recommendations]
    assert tiers == ["High Chance", "High Chance", "Borderline", "Reach"]
    assert all(r.calculated_aggregate == 78.75 for r in response.recommendations)
    # FAST needs an NU score; the NET score is never reused for it.
    assert "FAST-NUCES" not in {r.university for r in response.recommendations}
    assert "FIXTURE FAST Programme" in response.reply_markdown
    assert "your NU test score (obtained and total) for FAST-NUCES" in response.reply_markdown
    for rec in response.recommendations:
        assert rec.citation == "[FIXTURE_Cutoffs_2026.pdf, Page 1]"
        assert "does not guarantee admission" in rec.reasoning
        assert not any(word in rec.reasoning.lower() for word in PROMISE_WORDS)
    assert not implies_admission_promise(response.reply_markdown)


def test_recommendations_are_isolated_per_session(monkeypatch):
    monkeypatch.setattr(agent, "verified_catalog", lambda: _fixture_catalog())
    nust = _ask("Recommend programmes for me.", NET_PROFILE)
    fast_profile = NET_PROFILE.model_copy(update={"entry_test_type": "NU",
                                                  "entry_test_obtained": 80,
                                                  "entry_test_total": 100})
    fast = _ask("Recommend programmes for me.", fast_profile)
    assert {r.university for r in nust.recommendations} == {"NUST"}
    assert {r.university for r in fast.recommendations} == {"FAST-NUCES"}


def test_ui_shows_recommendation_cards(monkeypatch):
    monkeypatch.setattr(agent, "verified_catalog", lambda: _fixture_catalog()[:2])
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    at.chat_input[0].set_value(
        "My Matric is 990/1100, FSc 990/1100, NET 150/200. Recommend programmes for me."
    ).run()
    assert not at.exception
    text = "\n".join(md.value for message in at.chat_message for md in message.markdown)
    # Phase I5 cards (presentation adapter): tier, cited closing merit and evidence.
    assert any(sub.value == "Programme options" for sub in at.subheader)
    assert "FIXTURE Borderline Programme" in text and "FIXTURE Reach Programme" in text
    assert "78% [FIXTURE_Cutoffs_2026.pdf, Page 1]" in text
    assert ">Borderline<" in text and ">Reach<" in text
    assert any("Evidence: [FIXTURE_Cutoffs_2026.pdf, Page 1]" in c.value for c in at.caption)
