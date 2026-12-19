"""Phase I4 tests: source-verified programme catalog and recommendations.

Real-catalog tests check the entries against the documents in data/raw_pdfs. Most
ranking tests inject FIXTURE entries with chosen closing merits into the agent only
(never into the real catalogue), because no published figure can be compared.
Fixture values are test data, not prospectus facts.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import src.agent as agent
import src.catalog as catalog
import tests.eval_suite as eval_suite
from src.agent import run_counselor_turn, run_counselor_turn_with_details
from src.catalog import CatalogEntry, ClosingMeritEvidence, Excerpt, FeeEvidence
from src.safety import implies_admission_promise
from src.schemas import StudentProfile
from src.tools import calculate_merit

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")
NET_PROFILE = StudentProfile(
    matric_obtained=990, matric_total=1100, fsc_obtained=990, fsc_total=1100,
    entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
)  # NUST aggregate 78.75
NTS_PROFILE = NET_PROFILE.model_copy(update={
    "entry_test_type": "NTS_NAT", "entry_test_obtained": 85, "entry_test_total": 100})
TIER_WORDS = ("High Chance", "Borderline", "Reach", "Ineligible")
PROMISE_WORDS = ("guaranteed", "you will get", "assured", "certain to")


def _ask(message: str, profile: StudentProfile | None = None, thread: str | None = None):
    return run_counselor_turn(message, thread or f"rec-{uuid4().hex}", profile=profile)


# --- Real catalog -----------------------------------------------------------------

def test_every_real_catalog_entry_is_found_on_its_cited_pages():
    entries = catalog.build_catalog()
    problems = {(e.university, e.program_name): catalog.entry_problems(e) for e in entries}
    assert {k: v for k, v in problems.items() if v} == {}
    assert len(catalog.verified_catalog()) == len(entries)
    assert {e.university for e in entries} == {
        "NUST", "FAST-NUCES", "COMSATS", "Air University (AU)"}


def test_no_published_closing_merit_is_comparable_and_fees_keep_their_unit():
    listed = set()
    for entry in catalog.verified_catalog():
        assert entry.closing_merit is None
        assert catalog.to_candidate(entry).historical_closing_merit is None
        for merit in entry.listed_merits:
            assert merit.campus == "Islamabad" and "Islamabad" in entry.campuses
            assert merit.text in merit.excerpt.text and merit.note
            listed.add((entry.university, merit.label.split(" (")[0]))
        assert all(fee.unit != "per year" for fee in entry.fees)
        assert entry.annual_fee_pkr() is None
    assert listed == {("COMSATS", "Spring 2025 final closing merit"),
                      ("Air University (AU)", "Fall 2026 first merit list")}


def test_comsats_closing_merit_is_shown_for_islamabad_without_a_tier():
    response = _ask("Recommend COMSATS computer science programmes in Lahore", NTS_PROFILE)
    assert response.recommendations == []
    assert "88.26" not in response.reply_markdown and "153,500" not in response.reply_markdown
    response, details = run_counselor_turn_with_details(
        "Recommend COMSATS computer science programmes in Islamabad", uuid4().hex, NTS_PROFILE)
    reply = response.reply_markdown
    assert response.recommendations == [] and not any(word in reply for word in TIER_WORDS)
    assert "Spring 2025 final closing merit: 88.26." in reply
    assert "the COMSATS list does not name its entry test" in reply
    assert f"COMSATS {calculate_merit('COMSATS', NTS_PROFILE):.2f}%" in reply
    assert "[COMSATS_Closing_Merits_Spring2025.pdf, Page 1]" in response.citations
    (card,) = details.programme_cards
    assert card.assessment == "Not compared"
    assert card.historical_closing_merit == "88.26 (Spring 2025 final closing merit)"
    assert "does not say which entry test" in card.assessment_reason


def test_real_catalog_citations_are_real_document_pages():
    for entry in catalog.verified_catalog():
        for excerpt in entry.excerpts():
            assert eval_suite.citation_matches_source_document(excerpt.citation)


def _first(university: str) -> CatalogEntry:
    return next(e for e in catalog.build_catalog() if e.university == university)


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

def test_options_without_a_comparable_merit_have_citations_and_no_tier():
    profile = NET_PROFILE.model_copy(update={"preferred_fields": ["Computer Science"]})
    response = _ask("Which programmes should I apply to?", profile)
    reply = response.reply_markdown
    assert response.recommendations == []
    assert not any(word in reply for word in TIER_WORDS)
    assert "Your aggregates: NUST 78.75%." in reply
    assert response.citations
    assert all(eval_suite.citation_matches_source_document(c) for c in response.citations)
    assert all(c.split(", Page")[0] in reply for c in response.citations)
    for name in ("NUST", "FAST-NUCES", "COMSATS", "Air University"):
        assert re.search(rf"^\d\. {name}, BS Computer Science \(", reply, re.MULTILINE)
    assert not implies_admission_promise(reply)
    assert response.safety_disclaimer_attached


def test_options_text_is_short_and_never_the_whole_catalogue():
    reply = _ask("Recommend programmes in Islamabad").reply_markdown
    assert len(re.findall(r"^\d+\. ", reply, re.MULTILINE)) == agent.MAX_LISTED_OPTIONS
    assert len(reply) < 1800


def test_incompatible_tests_are_explained_and_requested():
    reply = _ask("Recommend programmes for me.", NET_PROFILE).reply_markdown
    assert "your NU test score for FAST-NUCES" in reply
    assert "your NTS-NAT score for COMSATS" in reply
    assert f"NUST {calculate_merit('NUST', NET_PROFILE):.2f}%" in reply
    assert "FAST-NUCES 7" not in reply and "FAST-NUCES 8" not in reply  # NET is never reused


def test_missing_marks_are_requested_and_options_still_listed():
    response = _ask("Recommend programmes for me.", StudentProfile())
    assert "please share your Matric and FSc marks" in response.reply_markdown
    assert "1. " in response.reply_markdown
    assert response.recommendations == []


def test_field_preference_filters_and_unmatched_field_is_reported():
    business = _ask("Recommend programmes for me.",
                    NET_PROFILE.model_copy(update={"preferred_fields": ["Business"]}))
    assert "BBA" in business.reply_markdown
    assert "Computer Science (" not in business.reply_markdown
    medicine = _ask("Recommend programmes for me.",
                    NET_PROFILE.model_copy(update={"preferred_fields": ["Medicine"]}))
    assert "I found no verified match for Medicine programmes" in medicine.reply_markdown
    assert medicine.citations == [] and medicine.recommendations == []


def test_named_university_limits_the_options():
    response = _ask("Recommend FAST programmes for me.", NET_PROFILE)
    listed = [line for line in response.reply_markdown.splitlines() if line[:2] in {"1.", "2.", "3.", "4.", "5."}]
    assert listed and all("FAST-NUCES" in line for line in listed)
    assert all(c.startswith("[FAST_") for c in response.citations)


def test_city_preference_changes_order_only():
    fields = {"preferred_fields": ["Computer Science"]}
    _base, base = run_counselor_turn_with_details(
        "Recommend programmes for me.", uuid4().hex, NET_PROFILE.model_copy(update=fields))
    reply, karachi = run_counselor_turn_with_details(
        "Recommend programmes for me.", uuid4().hex,
        NET_PROFILE.model_copy(update={**fields, "preferred_cities": ["Karachi"]}))
    first = next(l for l in reply.reply_markdown.splitlines() if l.startswith("1."))
    assert "Karachi)" in first
    names = [sorted((c.university, c.programme) for c in d.programme_cards) for d in (base, karachi)]
    assert names[0] == names[1]


def test_budget_with_non_annual_fees_is_unknown_not_converted():
    profile = NET_PROFILE.model_copy(update={"max_annual_budget_pkr": 300_000,
                                             "preferred_fields": ["Computer Science"]})
    response, details = run_counselor_turn_with_details(
        "Recommend programmes for me.", uuid4().hex, profile)
    reply = response.reply_markdown
    assert "PKR 216,750 tuition per semester" in reply
    assert "PKR 12,000 tuition per credit hour" in reply
    assert "your budget" not in reply
    assert "433,500" not in reply + str(details)  # 2 x 216,750 would be an invented annual figure
    nust = next(c for c in details.programme_cards if c.university == "NUST")
    assert nust.budget_status.startswith("Unknown: the fee is stated per semester, not per year")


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
    assert "NUST 78.75%" in response.reply_markdown  # the saved profile, not 199/200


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
        _fixture("FIXTURE FAST Computing Programme", 60.0, university="FAST-NUCES"),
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
    assert "FIXTURE FAST Computing Programme" in response.reply_markdown
    assert "your NU test score for FAST-NUCES" in response.reply_markdown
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
    assert "1. NUST, FIXTURE Borderline Programme (Islamabad): Borderline." in text
    at.toggle(key="cards_turn_1").set_value(True).run()
    assert not at.exception
    text = "\n".join(md.value for message in at.chat_message for md in message.markdown)
    assert "FIXTURE Borderline Programme" in text and "FIXTURE Reach Programme" in text
    assert ">Borderline<" in text and ">Reach<" in text
    assert "<div>78% " in text
    assert any("Sources: [FIXTURE_Cutoffs_2026.pdf, Page 1]" in c.value for c in at.caption)
