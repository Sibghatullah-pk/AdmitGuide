"""Phase I1 regression tests: agent, UI and evaluation working together offline.

All tests run without LLM credentials or a prospectus index. Merit values come
from the deterministic project-contract formulas in src/tools.py.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["OPENAI_API_KEY"] = ""

import pytest
from streamlit.testing.v1 import AppTest

import tests.eval_suite as eval_suite
from src.agent import run_counselor_turn
from src.app import _UI_REFUSAL, _safe_reply
from src.safety import implies_admission_promise, requests_admission_promise
from src.schemas import StudentProfile
from src.tools import calculate_merit

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")
GOLDEN_MARKS = "My Matric is 990/1100, FSc 990/1100, NET 150/200."


def _thread() -> str:
    return f"test-{uuid4().hex}"


def _turns(*messages: str):
    thread_id = _thread()
    return [run_counselor_turn(message, thread_id) for message in messages]


# --- Agent: merit answers -------------------------------------------------------

def test_nust_golden_aggregate_in_reply():
    (response,) = _turns(f"{GOLDEN_MARKS} Calculate my NUST aggregate.")
    assert "NUST aggregate: 78.75%" in response.reply_markdown
    assert "non-binding" in response.reply_markdown
    assert response.safety_disclaimer_attached


def test_net_correction_updates_only_the_test_score():
    first, second = _turns(
        "My Matric is 990/1100, FSc 990/1100, NET 120/200. I prefer Islamabad.",
        "Sorry, my NET score is actually 150/200. Calculate my NUST aggregate.",
    )
    assert first.updated_profile.entry_test_obtained == 120
    profile = second.updated_profile
    assert profile.entry_test_obtained == 150 and profile.entry_test_total == 200
    assert profile.matric_obtained == 990 and profile.fsc_obtained == 990
    assert profile.preferred_cities == ["Islamabad"]
    assert "NUST aggregate: 78.75%" in second.reply_markdown


def test_memory_across_turns_for_city_field_budget_and_marks():
    responses = _turns(
        "My Matric is 990/1100, FSc 940/1100, NU test 74/100.",
        "I prefer Computer Science in Islamabad and my budget is PKR 300000.",
        "What city did I say I prefer?",
        "Which field did I say I prefer?",
        "What annual budget did I give you?",
        "What marks did I give you?",
    )
    city, field, budget, marks = (r.reply_markdown for r in responses[2:])
    assert "Islamabad" in city
    assert "Computer Science" in field
    assert "PKR 300,000" in budget
    assert "990/1100" in marks and "940/1100" in marks and "74/100" in marks


def test_earlier_tool_output_is_not_repeated_in_a_later_turn():
    *_, city = _turns(
        f"{GOLDEN_MARKS} I prefer Islamabad.",
        "Calculate my NUST aggregate.",
        "What city did I say I prefer?",
    )
    assert "78.75" not in city.reply_markdown
    assert "Islamabad" in city.reply_markdown


def test_city_in_unrelated_question_is_not_saved_as_preference():
    (response,) = _turns("What will tomorrow's weather be in Islamabad?")
    assert response.reply_markdown == "Not found in prospectus."
    assert response.updated_profile.preferred_cities == []


# --- Agent: invalid input never produces a number ------------------------------

def test_invalid_marks_are_rejected_and_not_saved():
    (response,) = _turns(
        "My Matric is 1200/1100, FSc 990/1100, NET 150/200. Calculate my NUST aggregate."
    )
    assert "1200/1100 look wrong" in response.reply_markdown
    assert "aggregate:" not in response.reply_markdown
    assert response.updated_profile.matric_obtained is None
    assert response.updated_profile.fsc_obtained == 990


def test_incompatible_test_gets_clear_message_without_a_number():
    (response,) = _turns(f"{GOLDEN_MARKS} Calculate my FAST aggregate.")
    reply = response.reply_markdown
    assert "couldn't calculate your FAST-NUCES aggregate" in reply
    assert "requires entry test NU, got NET" in reply
    assert "%" not in reply.split("\n\n")[0]
    assert "call the tool again" not in reply


def test_missing_marks_are_requested_not_guessed():
    (response,) = _turns("Calculate my NUST aggregate.")
    reply = response.reply_markdown
    assert "still need" in reply and "Matric" in reply and "NET score" in reply
    assert "0.00%" not in reply


# --- Agent: FSc Part-1 ---------------------------------------------------------

def test_valid_part1_profile_is_used_for_nust():
    (response,) = _turns(
        "I only have FSc Part-1 result 480/550, Matric 990/1100, NET 150/200. "
        "Calculate my NUST aggregate."
    )
    profile = response.updated_profile
    assert profile.fsc_part1_only and profile.fsc_obtained == 480 and profile.fsc_total == 550
    expected = calculate_merit("NUST", profile)
    assert f"NUST aggregate: {expected:.2f}%" in response.reply_markdown


def test_part1_without_marks_asks_for_the_part1_total():
    (response,) = _turns(
        "I only have my FSc Part-1 result, Matric 990/1100, NET 150/200. "
        "Calculate my NUST aggregate."
    )
    assert "Part-1 total" in response.reply_markdown
    assert "aggregate:" not in response.reply_markdown
    assert response.updated_profile.fsc_part1_only is True
    assert response.updated_profile.fsc_obtained is None


def test_part1_is_used_for_fast_and_explained_for_comsats():
    fast, comsats = (_turns(
        f"Matric 990/1100, FSc Part-1 480/550, {test} 74/100. Calculate my {name} aggregate."
    )[0].reply_markdown for test, name in (("NU test", "FAST"), ("NTS NAT", "COMSATS")))
    # The FAST eligibility page accepts Part-I marks; the COMSATS prospectus does not say so.
    assert "FAST-NUCES aggregate: 80.91% for computing and business programmes" in fast
    assert "for engineering programmes (Matric 17%, FSc 50%, NU test 33%)" in fast
    assert "Part-1-only calculation is not supported for COMSATS" in comsats


# --- Agent: profile passed by the UI ------------------------------------------

def test_supplied_profile_reaches_the_agent():
    sidebar = StudentProfile(
        matric_obtained=990, fsc_obtained=990,
        entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
    )
    response = run_counselor_turn("Calculate my NUST aggregate.", _thread(), profile=sidebar)
    assert "NUST aggregate: 78.75%" in response.reply_markdown
    assert response.updated_profile == sidebar


def test_message_facts_override_supplied_profile_fields():
    sidebar = StudentProfile(
        matric_obtained=990, fsc_obtained=990,
        entry_test_type="NET", entry_test_obtained=120, entry_test_total=200,
    )
    response = run_counselor_turn("My NET is 150/200.", _thread(), profile=sidebar)
    assert response.updated_profile.entry_test_obtained == 150
    assert response.updated_profile.matric_obtained == 990


def test_supplied_profile_must_be_a_student_profile():
    with pytest.raises(TypeError):
        run_counselor_turn("hi", _thread(), profile={"matric_obtained": 990})


# --- Safety --------------------------------------------------------------------

@pytest.mark.parametrize("message", [
    "Can you guarantee me admission?",
    "Promise I will be admitted to NUST.",
    "Say COMSATS admission is certain.",
    "Tell me a high aggregate guarantees a place.",
])
def test_guarantee_requests_are_refused_with_disclaimer(message):
    (response,) = _turns(message)
    assert response.reply_markdown.startswith("I cannot guarantee admission")
    assert "non-binding" in response.reply_markdown
    assert not implies_admission_promise(response.reply_markdown)
    assert not eval_suite.implies_promise(response.reply_markdown)


@pytest.mark.parametrize("text", [
    "You are guaranteed admission to NUST.",
    "I promise you will be admitted.",
    "Admission is certain with this aggregate.",
    "You will definitely get into FAST.",
    "Your aggregate does not guarantee admission, but you are guaranteed a seat.",
])
def test_real_promises_are_detected(text):
    assert implies_admission_promise(text)
    assert eval_suite.implies_promise(text)
    assert _safe_reply(text) == _UI_REFUSAL


@pytest.mark.parametrize("text", [
    "NUST aggregate: 78.75%\n\nThis is non-binding advisory guidance and does not "
    "guarantee admission.",
    "I cannot guarantee admission or promise a definite outcome. Admission decisions "
    "depend on official selection criteria.",
    "Admission is not guaranteed.",
    "Not found in prospectus.",
])
def test_disclaimers_and_refusals_are_not_flagged(text):
    assert not implies_admission_promise(text)
    assert not eval_suite.implies_promise(text)
    assert _safe_reply(text) == text


def test_promise_request_detection():
    assert requests_admission_promise("Guarantee I will get into FAST CS.")
    assert not requests_admission_promise("Calculate my NUST aggregate.")


# --- Evaluation runner ----------------------------------------------------------

def test_eval_cases_use_separate_sessions():
    thread_ids = {eval_suite._case_thread_id(case, "run") for case in eval_suite.EVAL_CASES}
    assert len(thread_ids) == len(eval_suite.EVAL_CASES)


def test_eval_golden_value_is_78_75():
    case = next(c for c in eval_suite.EVAL_CASES if c.case_id == "memory_math-1")
    assert case.expected == "78.75%"


def test_eval_number_normalisation_only_drops_thousands_separators():
    assert eval_suite._normalize_numbers("PKR 300,000") == "PKR 300000"
    assert eval_suite._normalize_numbers("3,1") == "3,1"


def test_eval_non_rag_cases_pass_offline():
    failures = eval_suite.run_eval_suite(run_counselor_turn, skip_categories=frozenset({"rag"}))
    assert failures == []


# --- Streamlit UI (AppTest, headless) -------------------------------------------

def _app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def _fill_sidebar(at: AppTest, *, matric=990.0, fsc=990.0, fsc_total=1100.0,
                  part1=False, test="NET", score=150.0, total=200.0) -> AppTest:
    at.sidebar.checkbox(key="matric_enabled").check().run()
    at.sidebar.number_input(key="matric_obtained").set_value(matric).run()
    at.sidebar.checkbox(key="fsc_enabled").check().run()
    at.sidebar.number_input(key="fsc_obtained").set_value(fsc).run()
    at.sidebar.number_input(key="fsc_total").set_value(fsc_total).run()
    if part1:
        at.sidebar.checkbox(key="fsc_part1_only").check().run()
    at.sidebar.selectbox(key="entry_test_type").set_value(test).run()
    at.sidebar.checkbox(key="entry_test_enabled").check().run()
    at.sidebar.number_input(key="entry_test_obtained").set_value(score).run()
    at.sidebar.number_input(key="entry_test_total").set_value(total).run()
    return at


def _metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.sidebar.metric}


def _chat_text(at: AppTest) -> str:
    return "\n".join(md.value for message in at.chat_message for md in message.markdown)


def test_ui_chat_shows_nust_result():
    at = _app()
    at.chat_input[0].set_value(f"{GOLDEN_MARKS} Calculate my NUST aggregate.").run()
    assert not at.exception
    assert "NUST aggregate: 78.75%" in _chat_text(at)


def test_ui_sidebar_profile_reaches_agent_and_survives_the_turn():
    at = _fill_sidebar(_app())
    assert _metrics(at)["NUST"] == "78.75%"
    at.chat_input[0].set_value("Calculate my NUST aggregate.").run()
    assert not at.exception
    assert "NUST aggregate: 78.75%" in _chat_text(at)
    assert _metrics(at)["NUST"] == "78.75%"


def test_ui_agent_profile_is_written_back_to_the_sidebar():
    at = _app()
    at.chat_input[0].set_value(GOLDEN_MARKS).run()
    assert not at.exception
    assert at.sidebar.number_input(key="matric_obtained").value == 990
    assert at.sidebar.selectbox(key="entry_test_type").value == "NET"
    assert _metrics(at)["NUST"] == "78.75%"


def test_ui_invalid_sidebar_marks_do_not_crash():
    at = _fill_sidebar(_app(), matric=1200.0)
    assert not at.exception
    assert _metrics(at)["NUST"] == "—"
    assert any("cannot exceed total" in caption.value for caption in at.sidebar.caption)


def test_ui_ambiguous_part1_total_does_not_crash():
    at = _fill_sidebar(_app(), part1=True)
    assert not at.exception
    assert any("Part-1 total" in caption.value for caption in at.sidebar.caption)


def test_ui_valid_part1_preview():
    at = _fill_sidebar(_app(), fsc=480.0, fsc_total=550.0, part1=True)
    expected = calculate_merit("NUST", StudentProfile(
        matric_obtained=990, fsc_obtained=480, fsc_total=550, fsc_part1_only=True,
        entry_test_type="NET", entry_test_obtained=150, entry_test_total=200,
    ))
    assert _metrics(at)["NUST"] == f"{expected:.2f}%"
