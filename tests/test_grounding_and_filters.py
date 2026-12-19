"""Phase I6 and I6.1 tests: direct evidence, answer status, spelling and campus filters.

Everything runs offline. "Live" cases use a fake model, never a provider. Programme
and fee expectations come from the verified catalog and the PDFs in data/raw_pdfs.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from streamlit.testing.v1 import AppTest

import src.agent as agent
import src.catalog as catalog
import src.evidence as evidence
import tests.eval_suite as eval_suite
from src.agent import ANSWER_SOURCES, FALLBACK, run_counselor_turn_with_details
from src.evidence import direct_answer, printed_after, printed_columns, printed_section
from src.request_filters import correct_spelling, parse_programme_request
from src.schemas import RetrievalResult, StudentProfile
from src.tools import calculate_merit

needs_index = pytest.mark.skipif(not eval_suite.rag_index_available(),
                                 reason="prospectus index not built")
APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")
MARKS = dict(matric_obtained=1000, matric_total=1100, fsc_obtained=480, fsc_total=550)
NUST_P2 = "[NUST_Prospectus_2025.pdf, Page 2]"
FAST_FEES = "[FAST_Fees_2026.pdf, Page 1]"
FAST_FEE_TEXT = (
    f"Source: {FAST_FEES}\n"
    "For the academic year 2026-27 the tuition fee per credit hour applicable to all batches\n"
    "is as follows:\n"
    "BBA / BS Rs. 12,000\nMBA / MS Rs. 12,000\nPhD Rs. 12,000\n"
)


def _profile(test: str | None = None, obtained: float = 70, total: float = 100, **extra):
    marks = dict(MARKS, entry_test_type=test, entry_test_obtained=obtained,
                 entry_test_total=total) if test else dict(MARKS)
    return StudentProfile(**marks, **extra)


def _turn(message: str, profile: StudentProfile | None = None, thread: str | None = None):
    return run_counselor_turn_with_details(message, thread or f"i6-{uuid4().hex}", profile)


class _FakeLLM:
    """Answers each stage (routing, rewrite, summary) with its own canned reply."""

    def __init__(self, routing=None, rewrite="", summary=""):
        self.replies = {"routing": routing or AIMessage(content=""),
                        "rewrite": AIMessage(content=rewrite),
                        "summary": AIMessage(content=summary)}
        self.stages: list[str] = []

    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema):
        return SimpleNamespace(invoke=self._extraction)

    def _extraction(self, _messages):
        self.stages.append("extraction")
        # A model guess that must never change the filters of a request.
        return StudentProfile(preferred_fields=["Medicine"], preferred_cities=["Karachi"])

    def invoke(self, messages):
        system = next(str(m.content) for m in messages if isinstance(m, SystemMessage))
        stage = ("rewrite" if system == agent.REWRITE_PROMPT
                 else "summary" if system == agent.SYNTHESIS_PROMPT else "routing")
        self.stages.append(stage)
        return self.replies[stage]


def _search_tool_call(query: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "search_prospectus", "args": {"query": query}, "id": "c1", "type": "tool_call"}])


def _install(monkeypatch, *results, llm=None):
    queue = list(results)
    monkeypatch.setattr(
        agent, "_real_search_prospectus",
        lambda query, university=None, coverage_query=None:
            queue.pop(0) if len(queue) > 1 else queue[0])
    if llm is not None:
        monkeypatch.setattr(agent, "LLM", llm)


def _found(text: str, *citations: str) -> RetrievalResult:
    return RetrievalResult(found=True, answer_context=text, citations=list(citations))


MISS = RetrievalResult(found=False, answer_context=FALLBACK, citations=[])


# --- 1. Relevant passages are not an answer ----------------------------------------


@pytest.mark.usefixtures("documents_only")
@pytest.mark.parametrize("question", [
    "What is the FAST tuition fee per semester?",        # the page states per credit hour
    "What is the FAST hostel fee?",                      # another fee type
    "Is the FAST tuition fee refundable?",               # no refund rule in the passage
    "What is the closing merit at FAST?",
    "What are the FAST eligibility criteria for BS Computer Science?",
])
def test_fee_passage_does_not_answer_other_questions(monkeypatch, question):
    _install(monkeypatch, _found(FAST_FEE_TEXT, FAST_FEES))
    response, details = _turn(question)
    assert response.reply_markdown == FALLBACK
    assert response.citations == []
    assert details.answer_source == ANSWER_SOURCES["no_direct_evidence"]


def test_passage_about_the_net_without_a_condition_is_not_eligibility():
    text = f"Source: {FAST_FEES}\nThe result of NET remains valid for current admission cycle only."
    assert direct_answer("What are the eligibility criteria for the NET?", text) is None
    assert "remains valid" in direct_answer("How long is the NET result valid?", text).markdown


def test_fast_fee_keeps_its_unit_year_and_programme_labels():
    answer = direct_answer("What is the FAST-NUCES tuition fee per credit hour?", FAST_FEE_TEXT)
    assert ('From the section "For the academic year 2026-27 the tuition fee per credit hour '
            'applicable to all batches is as follows:"') in answer.markdown
    assert f'- "BBA / BS Rs. 12,000" {FAST_FEES}' in answer.markdown
    assert answer.citations == [FAST_FEES]


def test_one_table_row_keeps_its_table_heading():
    text = (
        "Source: [NUST_Fees_2026.pdf, Page 1]\n"
        "Admissions Fee Structure UNDERGRADUATE FINANCIAL MATTERS Fee Structure for National\n"
        "Students (In PKR) for the year 2026-27:\n"
        "Engineering / Computing /\nNatural Sciences / Applied\nSciences/HND\n"
        "Architecture,\nSocial\nSciences &\nBusiness\nStudies\n"
        "Admission Processing Fee 35,000 35,000\n"
        "Tuition Fee (per semester) 216,750 302,950\n"
    )
    quote = direct_answer("What is the NUST tuition fee per semester?", text).markdown
    assert "Fee Structure for National Students (In PKR) for the year 2026-27:" in quote
    assert "Engineering / Computing" in quote
    assert "Tuition Fee (per semester) 216,750" in quote
    assert "UNDERGRADUATE FINANCIAL MATTERS" not in quote  # web breadcrumb
    assert "Processing" not in quote


def test_two_figures_without_column_headings_are_not_quoted():
    text = "Source: [NUST_Fees_2026.pdf, Page 1]\nTuition Fee (per semester) 216,750 302,950\n"
    assert direct_answer("What is the NUST tuition fee per semester?", text) is None


def test_a_karachi_fee_page_does_not_answer_an_islamabad_question():
    row = "BS Computer Science 9,150 16 146,400"
    text = f"Source: [AU_Fees_2026.pdf, Page 1]\n{row}\n"
    karachi = direct_answer("What is the Air University fee for BS Computer Science?", text)
    assert "9,150" in karachi.markdown and "Karachi Campus page" in karachi.markdown
    assert direct_answer(
        "What is the Air University Islamabad fee for BS Computer Science?", text) is None


def test_missing_part_of_a_two_part_question_is_named():
    answer = direct_answer("What are the FAST tuition fee and closing merit?", FAST_FEE_TEXT)
    assert "BBA / BS Rs. 12,000" in answer.markdown
    assert "No direct evidence was found for: closing merit." in answer.markdown


# --- 2. NUST NET: the printed page, not the extracted text order --------------------

def test_net_rule_is_printed_under_eligibility_criteria_not_act_sat():
    heading, units = printed_section(NUST_P2, re.compile("ELIGIBILITY"))
    rule = "Minimum 60% aggregate marks each in SSC and HSSC OR equivalent exams."
    assert heading == "ELIGIBILITY CRITERIA"
    assert rule in units
    assert not any("ACT/SAT" in unit for unit in units)
    assert printed_after(NUST_P2, "submitting the following scores:-", rule) is False


def test_act_sat_question_is_not_answered_with_the_net_rule():
    text = (
        f"Source: {NUST_P2}\n"
        "this option and compete for ACT/SAT seats by taking ACT/SAT Test and\n"
        "submitting the following scores:-\n"
        "Minimum 60% aggregate marks each in SSC and HSSC OR equivalent exams.\n"
    )
    answer = direct_answer("What are the SAT eligibility requirements at NUST?", text)
    assert answer is None or "Minimum 60%" not in answer.markdown


@pytest.mark.usefixtures("documents_only")
@needs_index
@pytest.mark.parametrize("question, expected, unwanted", [
    ("What are the FAST-NUCES eligibility criteria?", "60% minimum marks", "MS "),
    ("What are the Air University eligibility criteria for BS Computer Science?",
     "at least 50% marks and having studied Mathematics", "BSIT"),
    ("How long is the NUST NET result valid?", "remains valid for current admission cycle",
     "Minimum 60%"),
])
def test_real_documents_answer_the_question_asked(question, expected, unwanted):
    response, _details = _turn(question)
    assert expected in response.reply_markdown
    assert unwanted not in response.reply_markdown


# --- 3. Status: which path wrote the answer ------------------------------------------

def test_routing_alone_is_not_reported_as_an_llm_answer(monkeypatch):
    llm = _FakeLLM(routing=_search_tool_call("tuition fee per credit hour"))
    _install(monkeypatch, _found(FAST_FEE_TEXT, FAST_FEES), llm=llm)
    response, details = _turn("the tuition fee per credit hour please")
    assert "BBA / BS Rs. 12,000" in response.reply_markdown
    assert llm.stages == ["routing"]
    assert details.model_status.startswith("LLM calls: routing by")
    assert details.answer_source == ANSWER_SOURCES["quotes"]
    assert not details.llm_answered


@pytest.mark.usefixtures("documents_only")
def test_query_rewrite_is_reported_separately_from_the_answer(monkeypatch):
    llm = _FakeLLM(rewrite="FAST tuition fee credit hour")
    _install(monkeypatch, MISS, _found(FAST_FEE_TEXT, FAST_FEES), llm=llm)
    _response, details = _turn("What is the FAST-NUCES tuition fee per credit hour?")
    assert llm.stages == ["rewrite"]
    assert details.model_status.startswith("LLM calls: query rewrite by")
    assert details.answer_source == ANSWER_SOURCES["quotes"]
    assert not details.llm_answered


NET_TEXT = (f"Source: {NUST_P2}\nThe result of NET remains valid for current admission cycle "
            "only. During an admission cycle, a candidate can appear in more than one NET.")


@pytest.mark.parametrize("summary, source, llm_answered", [
    (f"The NET result is valid for the current admission cycle only. {NUST_P2}", "summary", True),
    ("Not found in prospectus.", "abstained", False),
    (f"The NET result is valid for 3 years. {NUST_P2}", "quotes_not_summary", False),
])
def test_summary_outcomes_have_their_own_status(monkeypatch, summary, source, llm_answered):
    llm = _FakeLLM(summary=summary)
    _install(monkeypatch, _found(NET_TEXT, NUST_P2), llm=llm)
    response, details = _turn("How long is the NUST NET result valid?")
    assert llm.stages == ["summary"]
    assert details.model_status.startswith("LLM calls: summary by")  # the call was made ...
    assert details.answer_source == ANSWER_SOURCES[source]  # ... and this wrote the answer
    assert details.llm_answered is llm_answered
    assert (response.reply_markdown == FALLBACK) is (source == "abstained")


# --- 4. Spelling and calculation requests ---------------------------------------------

@pytest.mark.parametrize("raw, fixed", [
    ("Calculate my agreegate", "Calculate my aggregate"),
    ("calcualte my agregate", "calculate my aggregate"),
    ("Recomend programs in Islamabd", "Recommend programs in Islamabad"),
    ("eligiblity criteria", "eligibility criteria"),
])
def test_common_misspellings_are_corrected(raw, fixed):
    assert correct_spelling(raw) == fixed


@pytest.mark.parametrize("text", [
    "I like programming and my uncle is Sultan", "The calculated percentages are guaranteed",
    "Computer Science at COMSATS", "My legible notes",
])
def test_real_words_are_left_alone(text):
    assert correct_spelling(text) == text


@pytest.mark.parametrize("test, total, university", [
    ("NET", 200, "NUST"), ("NU", 100, "FAST-NUCES"), ("NTS_NAT", 100, "COMSATS"),
    ("AU_CBT", 100, "Air University"),
])
@pytest.mark.parametrize("message", [
    "Calculate my agreegate", "Please calculate using my saved marks"])
def test_calculation_infers_the_university_from_the_saved_test(message, test, total, university):
    profile = _profile(test, 70, total)
    response, details = _turn(message, profile)
    expected = calculate_merit(university, profile)
    assert f"{university} aggregate: {expected:.2f}%" in response.reply_markdown
    assert "You did not name a university" in response.reply_markdown
    assert details.answer_source == ANSWER_SOURCES["calculation"]


def test_calculation_asks_when_the_university_is_unclear():
    response, _details = _turn("Calculate my agreegate", _profile())
    assert response.reply_markdown.startswith("Which university")


def test_named_university_is_never_replaced_by_the_test():
    response, _details = _turn("Calculate my aggregate for NUST", _profile("NU"))
    assert "NUST requires entry test NET" in response.reply_markdown
    assert "FAST" not in response.reply_markdown


# --- 5. Campus, university and field filters --------------------------------------------

@pytest.mark.parametrize("text, cities, preferred, excluded", [
    ("Recommend programmes in Islamabad", ("Islamabad",), (), ()),
    ("Show CS programmes in Islamabad or Lahore", ("Islamabad", "Lahore"), (), ()),
    ("I prefer Islamabad. Recommend programmes", (), ("Islamabad",), ()),
    ("Recommend programmes, preferably in Islamabad", (), ("Islamabad",), ()),
    ("I prefer Islamabad only. Recommend programmes", ("Islamabad",), (), ()),
    ("Recommend programmes but not in Karachi", (), (), ("Karachi",)),
])
def test_explicit_locations_differ_from_preferences(text, cities, preferred, excluded):
    request = parse_programme_request(text)
    assert (request.cities, request.preferred_cities, request.excluded_cities) == (
        cities, preferred, excluded)


def _live(monkeypatch, mode: str, message: str):
    """Offline, a live model, or a live model that routes to the recommendation tool."""
    if mode == "offline":
        return message
    call = AIMessage(content="", tool_calls=[{
        "name": "recommend_programmes_tool", "args": {}, "id": "r1", "type": "tool_call"}])
    monkeypatch.setattr(agent, "LLM", _FakeLLM(routing=call))
    return message


def _assert_text_matches_cards(reply: str, cards) -> None:
    for position, card in enumerate(cards[:agent.MAX_LISTED_OPTIONS], start=1):
        name = card.university.replace(" (AU)", "")
        assert f"{position}. {name}, {card.programme} ({card.campus})" in reply


ISLAMABAD = {(name, "Islamabad") for name in (
    "NUST", "FAST-NUCES", "COMSATS", "Air University (AU)")}


@pytest.mark.parametrize("mode", ["offline", "live"])
@pytest.mark.parametrize("message, expected", [
    ("Recommend programmes in Islamabad for me", ISLAMABAD),
    ("Recommend programmes in Karachi for me",
     {("Air University (AU)", "Karachi"), ("FAST-NUCES", "Karachi"), ("NUST", "Karachi")}),
    ("Recommend programmes in Lahore for me", {("COMSATS", "Lahore"), ("FAST-NUCES", "Lahore")}),
    ("Recommend computer science programmes at NUST in Islamabad", {("NUST", "Islamabad")}),
    ("Recommend computer science programmes outside Karachi and not at FAST",
     ISLAMABAD - {("FAST-NUCES", "Islamabad")}),
    ("Recommend programmes in Islamabad based on my agreegate", ISLAMABAD),
])
def test_filters_apply_to_text_and_cards_in_both_modes(monkeypatch, mode, message, expected):
    response, details = _turn(_live(monkeypatch, mode, message), _profile("NET", 150, 200))
    found = {(c.university, c.campus.rsplit(", ", 1)[-1]) for c in details.programme_cards}
    assert found == expected
    _assert_text_matches_cards(response.reply_markdown, details.programme_cards)
    assert "Alternative" not in response.reply_markdown
    assert details.answer_source == ANSWER_SOURCES["catalog"]
    # No model guess was saved for a deterministic request.
    assert response.updated_profile.preferred_fields == []
    assert response.updated_profile.preferred_cities == []


def test_recommendation_routed_by_the_model_uses_the_same_filters(monkeypatch):
    message = "programmes in Islamabad"  # not recognised by the offline request pattern
    assert not agent.is_recommendation_request(message)
    response, details = _turn(_live(monkeypatch, "live", message))
    assert {c.campus.rsplit(", ", 1)[-1] for c in details.programme_cards} == {"Islamabad"}
    assert "routing by" in details.model_status and not details.llm_answered
    _assert_text_matches_cards(response.reply_markdown, details.programme_cards)


@pytest.mark.parametrize("mode", ["offline", "live"])
def test_field_university_and_campus_are_combined(monkeypatch, mode):
    message = "Recommend computer science programmes at Air University in Karachi"
    _response, details = _turn(_live(monkeypatch, mode, message))
    assert [(c.university, c.programme, c.campus) for c in details.programme_cards] == [
        ("Air University (AU)", "BS Computer Science", "Karachi")]


@pytest.mark.parametrize("mode", ["offline", "live"])
@pytest.mark.parametrize("message", [
    "Recommend FAST programmes in Quetta",
    "Recommend cyber security programmes in Quetta",
    "Recommend COMSATS cyber security programmes in Attock",
    "Recommend Air University programmes in Lahore",
])
def test_no_verified_match_is_short_and_lists_no_catalogue(monkeypatch, mode, message):
    response, details = _turn(_live(monkeypatch, mode, message))
    assert details.programme_cards == ()
    assert response.citations == []
    assert response.reply_markdown.startswith("I found no verified match for")
    assert "does not prove that the university has no such programme" in response.reply_markdown
    assert len(response.reply_markdown) < 450


@pytest.mark.parametrize("mode", ["offline", "live"])
def test_preferred_city_is_first_and_alternatives_are_labelled(monkeypatch, mode):
    thread = f"i6-{uuid4().hex}"
    _turn("I prefer Islamabad.", thread=thread)
    response, details = _turn(_live(monkeypatch, mode, "Recommend programmes"), thread=thread)
    notes = [card.location_note for card in details.programme_cards]
    preferred = [n for n in notes if n == "Preferred city: Islamabad"]
    assert len(preferred) > 40 and notes[:len(preferred)] == preferred
    assert all(note.startswith("Alternative: ") for note in notes[len(preferred):])
    assert "Alternative: Karachi, outside your preferred city" in notes
    assert "with Islamabad first" in response.reply_markdown
    few, _details = _turn(
        "Recommend NUST computer science programmes", _profile(preferred_cities=["Quetta"]))
    assert "1. NUST, BS Computer Science (NBC, Quetta)" in few.reply_markdown
    _assert_text_matches_cards(response.reply_markdown, details.programme_cards)


def test_explicit_city_overrides_a_saved_preference():
    profile = _profile(preferred_cities=["Karachi"])
    _response, details = _turn("Recommend programmes in Islamabad", profile)
    assert {c.campus.rsplit(", ", 1)[-1] for c in details.programme_cards} == {"Islamabad"}


@pytest.fixture
def unplaced(monkeypatch):
    """The real catalogue plus one programme whose source names no campus (none is left in it)."""
    real = catalog.verified_catalog()
    assert all(entry.campuses for entry in real)
    entry = next(e for e in real if e.program_name == "BE Biomedical Engineering")
    entry = dataclasses.replace(entry, campus=catalog.CAMPUS_NOT_STATED, campuses=(),
                                campus_labels=(), campus_evidence=None)
    rest = tuple(e for e in real if e.program_name != entry.program_name)
    monkeypatch.setattr(agent, "verified_catalog", lambda: (*rest, entry))


def test_campus_not_stated_is_left_out_with_a_note(unplaced):
    response, details = _turn("Recommend engineering programmes at Air University in Islamabad")
    assert details.programme_cards
    assert all("Islamabad" in card.campus for card in details.programme_cards)
    assert "Biomedical" not in response.reply_markdown
    assert ("1 matching Air University programme is left out because the source does not state the "
            "campus.") in response.reply_markdown


def test_campuses_come_from_the_cited_excerpt_and_fees_stay_with_their_campus():
    entries = catalog.verified_catalog()
    for entry in entries:
        for city in entry.campuses:
            assert city in entry.campus_evidence.text
        for fee in entry.fees:
            if "[AU_Fees_2026.pdf" in fee.excerpt.citation:
                assert fee.campus == "Karachi" and "Karachi" in entry.campuses
            if "[COMSATS_" in fee.excerpt.citation:
                assert fee.campus == "Islamabad"
    comsats = next(e for e in entries if e.university == "COMSATS")
    invented = catalog.CatalogEntry(
        university="COMSATS", program_name="X", campus="Quetta", fields=(),
        programme=comsats.programme,
        campus_evidence=comsats.campus_evidence, campuses=("Quetta",))
    assert any("campus Quetta is not written" in p for p in catalog.entry_problems(invented))
    _response, details = _turn("Recommend COMSATS programmes in Lahore")
    assert details.programme_cards and all(card.fees == (
        "Not found in the documents for this programme.",) for card in details.programme_cards)


def test_ui_shows_only_the_requested_campus_and_the_answer_path():
    at = AppTest.from_file(APP_PATH, default_timeout=180)
    at.run()
    at.chat_input[0].set_value("Recommend programmes in Islamabad").run()
    assert not at.exception
    chat = "\n".join(md.value for message in at.chat_message for md in message.markdown)
    assert "matching programmes in Islamabad. Here are 6 of them:" in chat
    assert "SEECS" in chat and "Karachi" not in chat
    assert "Final answer" not in chat and "LLM" not in chat  # diagnostics need debug mode


# --- 6. Phase I6.1: places and subjects the filters do not know --------------------------

@pytest.mark.parametrize("mode", ["offline", "live"])
@pytest.mark.parametrize("message, term", [
    ("Recommend only programmes in Murree", "Murree"),
    ("recommend programmes in murree", "murree"),
    ("Recommend Murree programmes", "Murree"),
    ("Recommend programmes near Dera Ismail Khan for me", "Dera Ismail Khan"),
    ("Recommend programmes outside Murree", "Murree"),
    ("Recommend computer science programmes in Murree", "Murree"),
    ("Recommend programmes. Only in Murree please.", "Murree"),
    ("Recommend programmes in Astrology", "Astrology"),  # a subject, not called a city
])
def test_unknown_explicit_term_is_explained_and_lists_nothing(monkeypatch, mode, message, term):
    response, details = _turn(_live(monkeypatch, mode, message))
    assert details.programme_cards == () and response.citations == []
    assert f'I could not match "{term}" to a campus city or programme field' in (
        response.reply_markdown)
    assert "Campus cities I have: Islamabad" in response.reply_markdown
    assert "Please name one of these, or a programme field." in response.reply_markdown


def test_unknown_city_next_to_a_known_one_is_noted_not_dropped():
    response, details = _turn("Recommend programmes in Islamabad or Murree")
    assert {c.campus.rsplit(", ", 1)[-1] for c in details.programme_cards} == {"Islamabad"}
    assert '"Murree" was not applied' in response.reply_markdown


@pytest.mark.parametrize("message", [
    "Recommend programmes in software engineering",
    "Recommend programmes in computer science and data science at NUST",
    "Recommend programmes in the field of artificial intelligence",
    "Recommend Computer Science programmes in Islamabad",
    "Recommend programmes in IT",
    "Recommend Air University programmes in Karachi",
    "Recommend programmes within my budget of PKR 300000",
    "Recommend programmes based on my marks in FSc and NET",
    "Recommend programmes for Fall 2026 in Islamabad and show the fees",
    "Recommend programmes in Pakistan",
    "Please Recommend Good Programmes In Islamabad For Me",
    "I prefer Islamabad. Recommend programmes",
    "Recommend programmes for me.",
    "",
    "Air University",
])
def test_programme_names_and_ordinary_phrases_are_not_unknown_places(message):
    request = parse_programme_request(message)
    assert request.unrecognized == () and request.unmatched == ()


def test_unknown_preferred_city_does_not_stop_the_list():
    # A wish only orders the options, as before.
    _response, details = _turn("I prefer Murree. Recommend programmes")
    assert len(details.programme_cards) == len(catalog.verified_catalog())


@pytest.mark.parametrize("mode", ["offline", "live"])
@pytest.mark.parametrize("message, excluded", [
    ("Recommend programmes outside Islamabad", "Islamabad"),
    ("Recommend programmes but not in Karachi", "Karachi"),
])
def test_excluded_city_also_leaves_out_unknown_campuses(monkeypatch, unplaced, mode, message, excluded):
    response, details = _turn(_live(monkeypatch, mode, message))
    assert details.programme_cards
    for card in details.programme_cards:
        assert card.campus != catalog.CAMPUS_NOT_STATED
        assert card.campus.rsplit(", ", 1)[-1] != excluded
    assert "programme is left out because the source does not state the campus" in (
        response.reply_markdown)
    _assert_text_matches_cards(response.reply_markdown, details.programme_cards)


def test_only_unknown_campuses_outside_a_city_gives_no_cards(unplaced):
    response, details = _turn("Recommend Air University biomedical engineering programmes outside Lahore")
    assert details.programme_cards == ()
    assert "does not state the campus" in response.reply_markdown


# --- 7. Phase I6.1: fee tables with one amount per programme group -------------------------

NUST_FEES = "[NUST_Fees_2026.pdf, Page 1]"
NUST_TITLE = "Fee Structure for National Students (In PKR) for the year 2026-27:"
COMPUTING = "Engineering / Computing / Natural Sciences / Applied Sciences/HND"
BUSINESS = "Architecture, Social Sciences & Business Studies"


def test_nust_fee_columns_are_read_from_the_printed_page():
    assert printed_columns(NUST_FEES, NUST_TITLE, "Tuition Fee (per semester) 216,750 302,950") == [
        (COMPUTING, "216,750"), (BUSINESS, "302,950")]
    # Amounts that are not on the page in this order have no column.
    assert printed_columns(NUST_FEES, NUST_TITLE, "Tuition Fee (per semester) 302,950 216,750") == []


@pytest.mark.usefixtures("documents_only")
@needs_index
@pytest.mark.parametrize("question, group, amount, other", [
    ("What is the NUST BS Computer Science tuition fee?", COMPUTING, "216,750", "302,950"),
    ("What is the NUST tuition fee for BBA?", BUSINESS, "302,950", "216,750"),
])
def test_nust_programme_fee_shows_only_its_own_group(question, group, amount, other):
    response, _details = _turn(question)
    reply = response.reply_markdown
    assert NUST_TITLE in reply and group in reply  # student category, year and group
    assert "Tuition Fee (per semester)" in reply and amount in reply
    assert other not in reply
    assert response.citations == [NUST_FEES]


@pytest.mark.usefixtures("documents_only")
@needs_index
def test_general_nust_fee_labels_each_amount_with_its_group():
    response, _details = _turn("What is the NUST tuition fee per semester?")
    lines = [ln for ln in response.reply_markdown.splitlines() if ln.startswith("- ")]
    assert len(lines) == 2
    assert COMPUTING in lines[0] and "216,750" in lines[0] and "302,950" not in lines[0]
    assert BUSINESS in lines[1] and "302,950" in lines[1] and "216,750" not in lines[1]


@pytest.mark.usefixtures("documents_only")
@needs_index
def test_international_question_never_gets_the_national_fee():
    response, _details = _turn(
        "What is the NUST tuition fee for international students in BS Computer Science?")
    assert "International Students (In USD)" in response.reply_markdown
    assert "USD 5,400" in response.reply_markdown
    assert "216,750" not in response.reply_markdown


def test_amounts_without_a_readable_column_or_label_are_not_quoted():
    unplaced = (f"Source: [NUST_Fees_2026.pdf, Page 3]\n{NUST_TITLE}\nGroup one\nGroup two\n"
                "Tuition Fee (per semester) 111,111 222,222\n")
    assert direct_answer("What is the NUST tuition fee per semester?", unplaced) is None
    unlabelled = ("Source: [NUST_Prospectus_2025.pdf, Page 1]\nFee Structure (National Students)\n"
                  "Admission Processing Fee\nSecurity Deposit\n35,000\n10,000\n")
    assert direct_answer("What is the NUST admission processing fee?", unlabelled) is None


def test_nust_catalog_fee_evidence_holds_only_its_own_amount():
    amounts = {"computing": 216_750, "engineering": 216_750, "sciences": 216_750,
               "business": 302_950, "social": 302_950}
    entries = [e for e in catalog.verified_catalog() if e.university == "NUST"]
    assert len(entries) > 30
    for entry in entries:
        (fee,) = entry.fees
        assert fee.amount_pkr == amounts[entry.group]
        other = {216_750: "302,950", 302_950: "216,750"}[fee.amount_pkr]
        assert other not in fee.excerpt.text


def test_comsats_campus_cell_is_printed_under_bs_cs():
    # Page 26: one cell spans the BS (CS) and BS (SE) columns; BS (DS) starts the next one.
    lines = evidence._cited_lines("[COMSATS_Prospectus_2026.pdf, Page 26]")

    def x_of(text: str, after: float = 0) -> float:
        return next(line.x for line in lines if line.text.startswith(text) and line.x > after)

    cell = [line for line in lines if line.text in (
        "Islamabad, Abbottabad, Wah,", "Lahore, Attock, Sahiwal & Vehari")]
    assert len(cell) == 2
    assert all(line.x < x_of("BS (CS)") < x_of("BS (SE)") < x_of("BS (DS)") for line in cell)
    assert x_of("Islamabad", after=cell[0].x) > x_of("BS (SE)")  # the next cell
    entry = next(e for e in catalog.verified_catalog() if e.university == "COMSATS")
    assert " ".join(line.text for line in cell) == "Islamabad, Abbottabad, Wah, " + (
        "Lahore, Attock, Sahiwal & Vehari")
    assert entry.campuses == (
        "Islamabad", "Abbottabad", "Wah", "Lahore", "Attock", "Sahiwal", "Vehari")
