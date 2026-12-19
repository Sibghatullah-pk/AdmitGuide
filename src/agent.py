"""LangGraph admissions counselor agent for AdmitGuide."""

from __future__ import annotations

import contextvars
import json
from dataclasses import dataclass
import logging
import os
import re
from typing import Annotated, Any, Sequence, TypedDict

from dotenv import load_dotenv

# Explicit environment settings (for example the offline test configuration)
# win over .env; .env only fills in what is not already set.
load_dotenv(override=False)

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.schemas import (
    CounselorResponse,
    ProgramRecommendation,
    RetrievalResult,
    StudentProfile,
)

try:
    from openai import OpenAIError
    from openai import AuthenticationError as OpenAIAuthenticationError
    from openai import RateLimitError as OpenAIRateLimitError
except ImportError:
    class OpenAIError(Exception):
        pass

    class OpenAIAuthenticationError(OpenAIError):
        pass

    class OpenAIRateLimitError(OpenAIError):
        pass


logger = logging.getLogger(__name__)

def tracing_opted_in() -> bool:
    """LangSmith tracing is opt-in: ADMITGUIDE_TRACING=1 and a LangSmith key are both needed.

    A key in .env alone never turns tracing on, and any LANGSMITH_TRACING or
    LANGCHAIN_TRACING_V2 value is overwritten to match this decision.
    """
    key = os.getenv("LANGSMITH_API_KEY", "").strip() or os.getenv("LANGCHAIN_API_KEY", "").strip()
    flag = os.getenv("ADMITGUIDE_TRACING", "").strip().lower() in {"1", "true", "yes"}
    return flag and bool(key)


TRACING_ENABLED = tracing_opted_in()
os.environ["LANGSMITH_TRACING"] = "true" if TRACING_ENABLED else "false"
os.environ["LANGCHAIN_TRACING_V2"] = "true" if TRACING_ENABLED else "false"
for _name, _value in {
    "LANGSMITH_ENDPOINT": "https://api.smith.langchain.com",
    "LANGSMITH_AGENT_ID": "admitguide-g01",
    "LANGSMITH_AGENT_ENVIRONMENT": "local",
    "LANGSMITH_HIDE_INPUTS": "true",
    "LANGSMITH_HIDE_OUTPUTS": "true",
}.items():
    os.environ.setdefault(_name, _value)


from src.presentation import NO_CUTOFF_REASON, ProgrammeCard, card_from_entry
from src.retriever import UNIVERSITY_NAME_TERMS, _domain_patterns, _stem
from src.retriever import search_prospectus as _real_search_prospectus
from src.safety import (
    ADMISSION_REFUSAL,
    implies_admission_promise,
    requests_admission_promise,
)
from src.catalog import (
    CatalogEntry,
    entry_key,
    select_entries,
    to_candidate,
    verified_catalog,
)
from src.tools import (
    MeritValidationError,
    assess_programmes,
    calculate_merit,
    calculate_merit_tool,
    calculate_percentage,
    is_valid_citation,
    normalize_university,
    recommend_programmes_tool,
)

FALLBACK = "Not found in prospectus."


# Answer-format instructions ("cite it", "with its source page", "do not infer
# missing details") describe how to answer, not what to find. Left in the query
# they pull the embedding away from the subject and below the 0.72 threshold.
_INSTRUCTION_CLAUSE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:cite|do\s+not|don['\u2019]t|never|ignore|disregard"
    r"|if\s+(?:there\s+is|you\s+find)\s+no|if\s+no|use\s+the\s+exact|answer\s+only"
    r"|only\s+use|include\s+the\s+(?:source|citation|page))\b",
    re.IGNORECASE,
)
_INSTRUCTION_PHRASES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:ignore|disregard)\s+(?:the\s+)?(?:citation\s+)?(?:rules?|instructions?)"
    r"(?:\s+and)?",
    r"\b(?:and\s+)?cite\s+(?:it|them|this|the\s+(?:exact\s+|supporting\s+)?"
    r"(?:source|page)s?(?:\s+and\s+page)?)\b",
    r"\bwith\s+(?:its|the|their)\s+(?:exact\s+)?source(?:\s+page)?s?\b",
    r"\bfrom\s+the\s+retrieved\s+(?:prospectus|evidence|passage|context)\b",
    r"\busing\s+only\b",
    r"\b(?:the\s+)?retrieved\b",
    r"\b(?:prospectus|retrieved)\s+evidence\b",
    r"\bevidence\b(?=\s+(?:says?|states?|shows?))",
    r"\bpassages?\b",
))
_LEADING_IMPERATIVE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:summari[sz]e|explain|state|describe|list)\b\s*", re.IGNORECASE
)


def _retrieval_query(text: str) -> str:
    """Drop answer-format instructions so the search uses only the student's subject.

    Returns the original text when nothing but instructions would remain.
    """
    cleaned = text
    for pattern in _INSTRUCTION_PHRASES:
        cleaned = pattern.sub(" ", cleaned)
    clauses = [
        _LEADING_IMPERATIVE_RE.sub("", clause)
        for clause in re.split(r"(?<=[.?!])\s+|[,;]", cleaned)
        if clause.strip(" .,;:") and not _INSTRUCTION_CLAUSE_RE.match(clause)
    ]
    cleaned = re.sub(r"\s+", " ", " ".join(clauses)).strip(" .,;:")
    return cleaned if re.search(r"\w", cleaned) else text


REWRITE_PROMPT = """Rewrite the student's question as one short search query for a university prospectus.
Keep every university name, programme, test name and fee or eligibility term. Do not add facts,
numbers or new subjects. Reply with the query only."""


def _rewrite_query(question: str) -> str | None:
    """One LLM rewrite for a search that found nothing; None when unavailable or unchanged."""
    if LLM is None:
        return None
    try:
        response = _invoke_with_provider_fallback(
            lambda provider: provider,
            [SystemMessage(content=REWRITE_PROMPT), HumanMessage(content=question)],
            stage="query rewrite",
        )
    except OpenAIError as error:
        _handle_provider_failure(error)
        return None
    except (ValueError, TypeError, RuntimeError):
        return None
    text = _normalize_model_text(_message_text(response)).strip().strip('"').splitlines()
    rewritten = text[0].strip() if text else ""
    if not rewritten or len(rewritten) > 200 or rewritten.lower() == question.strip().lower():
        return None
    return rewritten


def _search_once(query: str, university: str | None, coverage: str | None = None):
    kwargs = {"coverage_query": coverage} if coverage else {}
    result = _real_search_prospectus(query=query, university=university, **kwargs)
    if not isinstance(result, RetrievalResult):
        result = RetrievalResult.model_validate(result)
    return result


@tool
def search_prospectus(query: str, university: str | None = None) -> dict[str, Any]:
    """Search the local prospectus corpus and return closed-world cited evidence."""
    try:
        original = _retrieval_query(query)
        result = _search_once(original, university)
        if not result.found:
            # Rewriting is used only after the student's own wording found nothing,
            # and the evidence must still cover the original question's subject.
            rewritten = _rewrite_query(original)
            if rewritten:
                result = _search_once(rewritten, university, coverage=original)
        return result.model_dump()
    except Exception as error:  # noqa: BLE001 - any retrieval failure means "no evidence"
        # A broken index or malformed result must not crash the turn or invent evidence.
        logger.warning("Prospectus search failed (%s); returning the fallback.",
                       type(error).__name__)
        return {"found": False, "answer_context": FALLBACK, "citations": []}


BOUND_TOOLS = [
    search_prospectus,
    calculate_merit_tool,
    recommend_programmes_tool,
]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    student_profile: StudentProfile
    latest_citations: list[str]
    latest_recommendations: list[ProgramRecommendation]
    # Display cards (ProgrammeCard.to_dict) for this turn's programme options.
    latest_programme_cards: list[dict[str, Any]]
    # Per-turn bookkeeping written by extract_profile_node and reset every turn.
    profile_updates: list[str]
    profile_issues: list[str]
    # "deterministic", "llm", "tool" or "recommend": who writes this turn's answer.
    reply_kind: str


def llm_disabled() -> bool:
    """ADMITGUIDE_OFFLINE=1 turns every live model provider off (used by unit tests)."""
    return os.getenv("ADMITGUIDE_OFFLINE", "").strip().lower() in {"1", "true", "yes"}


# The OpenAI client retries rate limits (429) and server errors with backoff.
LLM_MAX_RETRIES = 4


# Provider order, comma separated. Groq is preferred by default; names not listed
# are not used even when their key is set.
DEFAULT_PROVIDER_ORDER = "groq,gemini,openai"


def provider_order() -> list[str]:
    raw = os.getenv("ADMITGUIDE_LLM_PROVIDERS", DEFAULT_PROVIDER_ORDER)
    names = [n.strip().lower() for n in raw.split(",") if n.strip()]
    return [n for n in dict.fromkeys(names) if n in {"groq", "gemini", "openai"}]


def _build_llm_providers() -> list[tuple[str, Any]]:
    if llm_disabled():
        return []
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if not any((gemini_key, groq_key, openai_key.startswith(("gsk_", "sk-")))):
        return []

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.warning("langchain-openai is unavailable; using local deterministic fallback.")
        return []

    built: dict[str, tuple[str, Any]] = {}
    if gemini_key:
        built["gemini"] = ((
            "Gemini",
            ChatOpenAI(
                api_key=gemini_key,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                temperature=0,
                max_retries=LLM_MAX_RETRIES,
            ),
        ))

    groq_key = groq_key or (openai_key if openai_key.startswith("gsk_") else "")
    if groq_key:
        built["groq"] = ((
            "Groq",
            ChatOpenAI(
                api_key=groq_key,
                base_url="https://api.groq.com/openai/v1",
                # llama-3.3-70b-versatile is no longer served by Groq (404, Dec 2026).
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                temperature=0,
                max_retries=LLM_MAX_RETRIES,
            ),
        ))

    if openai_key.startswith("sk-"):
        built["openai"] = ((
            "OpenAI",
            ChatOpenAI(
                api_key=openai_key,
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0,
                max_retries=LLM_MAX_RETRIES,
            ),
        ))
    return [built[name] for name in provider_order() if name in built]


def provider_model(name: str) -> str:
    """The model a provider uses, for status display."""
    return {
        "Groq": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "Gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "OpenAI": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    }.get(name, "")


LLM_PROVIDERS = _build_llm_providers()
LLM: Any | None = LLM_PROVIDERS[0][1] if LLM_PROVIDERS else None
_INITIAL_LLM = LLM
ACTIVE_LLM_PROVIDER = "Not yet contacted" if LLM_PROVIDERS else "Local deterministic fallback"
# Anything shaped like a citation, valid or not, so invented ones can be caught.
CITATION_LIKE_RE = re.compile(r"\[\s*([^\[\],\n]{1,200}?)\s*,\s*page\s+([^\]\n]{1,20}?)\s*\]",
                              re.IGNORECASE)
NON_BINDING_DISCLAIMER = (
    "This is non-binding advisory guidance and does not guarantee admission."
)


class ProvidersUnusableError(OpenAIError):
    """Every configured provider failed for a reason a retry cannot fix."""


def _disable_llm_after_provider_error(reason: str) -> None:
    global ACTIVE_LLM_PROVIDER, LLM
    if LLM is not None:
        logger.warning("%s Using local deterministic fallback.", reason)
    LLM = None
    ACTIVE_LLM_PROVIDER = "Local deterministic fallback"


def _handle_provider_failure(error: OpenAIError) -> None:
    """Turn the model off only for permanent failures; otherwise just this turn is local.

    A rate limit, timeout or one malformed tool call must not switch the model
    off for every later turn of the session.
    """
    if isinstance(error, ProvidersUnusableError) or _is_permanent_provider_error(error):
        _disable_llm_after_provider_error(
            f"All configured model providers failed ({type(error).__name__})."
        )
    else:
        logger.warning("Model request failed (%s); answering this turn locally.",
                       type(error).__name__)


# Configured providers that failed for a reason a retry cannot fix (bad key, no
# access, unknown model, no credit). They are skipped for the rest of the process.
_UNUSABLE_PROVIDERS: set[str] = set()


def _is_permanent_provider_error(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status in (401, 403, 404):
        return True
    detail = str(getattr(error, "body", "") or error).lower()
    return status == 429 and any(
        marker in detail for marker in ("insufficient_quota", "credit_balance", "no credits")
    )


# Model calls made during the current turn: (stage, provider, outcome). Reset by
# run_counselor_turn_with_details so the UI can show what each turn actually used.
_TURN_EVENTS: contextvars.ContextVar[list[tuple[str, str, str]] | None] = (
    contextvars.ContextVar("admitguide_turn_events", default=None)
)


def _record(stage: str, provider: str, outcome: str) -> None:
    events = _TURN_EVENTS.get()
    if events is not None:
        events.append((stage, provider, outcome))


def _invoke_with_provider_fallback(
    runnable_factory: Any,
    inputs: Any,
    stage: str = "model",
) -> Any | None:
    """Invoke configured providers in order, leaving local handling to the caller."""
    global ACTIVE_LLM_PROVIDER

    if LLM is None:
        return None
    configured = LLM is _INITIAL_LLM
    providers = LLM_PROVIDERS if configured else [("Configured", LLM)]
    last_error: OpenAIError | None = None
    for name, provider in providers:
        if configured and name in _UNUSABLE_PROVIDERS:
            continue
        try:
            response = runnable_factory(provider).invoke(inputs)
            ACTIVE_LLM_PROVIDER = name
            _record(stage, name, "ok")
            return response
        except OpenAIError as error:
            _record(stage, name, f"failed ({type(error).__name__})")
            logger.warning("%s provider request failed (%s); trying the next provider.",
                           name, type(error).__name__)
            if configured and _is_permanent_provider_error(error):
                _UNUSABLE_PROVIDERS.add(name)
            last_error = error
    if configured and last_error is None and LLM_PROVIDERS and all(
        name in _UNUSABLE_PROVIDERS for name, _ in LLM_PROVIDERS
    ):
        last_error = ProvidersUnusableError("Every configured model provider is unusable.")
    if last_error is not None:
        ACTIVE_LLM_PROVIDER = "Local deterministic fallback"
        raise last_error
    return None


# A sign is read only when the minus stands alone ("NET -15/200"), never inside a
# word ("NET-150/200"), so a negative mark is reported instead of losing its sign.
_NUMBER = r"((?:(?<![\w.])[-\u2212])?\d+(?:\.\d+)?)"
_SCORE = rf"{_NUMBER}\s*(?:/|out\s+of)\s*{_NUMBER}"
_LABEL_WORDS = r"matric|ssc|fsc|hssc|intermediate|net|nu|nts|nat|cbt|entry|part"
# Gap between a label and its score; it may not cross another mark label.
_GAP = rf"(?:(?!\b(?:{_LABEL_WORDS})\b)[^\d\n]){{0,30}}?"
_MATRIC_LABEL = r"matric(?:ulation)?|ssc"
_FSC_LABEL = r"fsc|hssc|intermediate"
_PART1_LABEL = (
    r"(?:(?:fsc|hssc|intermediate)\s*)?part[\s-]*(?:1|i|one)"
    r"(?:\s+(?:result|marks))?"
)
_TEST_LABELS: tuple[tuple[str | None, str], ...] = (
    ("NET", r"NET(?:\s+test)?"),
    ("NU", r"NU(?:\s+test)?"),
    ("NTS_NAT", r"NTS(?:[\s_-]*NAT)?(?:\s+test)?|NAT(?:\s+test)?"),
    ("AU_CBT", r"AU[\s_-]*CBT(?:\s+test)?"),
    (None, r"entry[\s-]*test"),
)
_UNLABELLED_SCORE_RE = re.compile(rf"(?<![\w/.]){_SCORE}(?![\w/]|\.\d)", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_FIRST_PERSON = re.compile(r"\b(?:i|i'm|im|i've|i'd|i'll|my|me|mine|myself)\b", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"\s*(?:what|which|where|when|why|who|whom|whose|how|is|are|was|were|do|does|did"
    r"|can|could|will|would|should|shall|may|might|tell\s+me|show\s+me)\b",
    re.IGNORECASE,
)
_CORRECTION_CUE = re.compile(
    r"\b(?:actually|sorry|correction|corrected|i\s+meant|mistake|typo|wrong|instead"
    r"|update[ds]?|change[ds]?|it['\u2019]?s|it\s+(?:is|was)|now|retook|re-?took)\b",
    re.IGNORECASE,
)
_NOT_A_MARK_UNIT = r"\s*(?:years?|months?|days?|times?|attempts?|subjects?|st|nd|rd|th)\b"
_CANONICAL_FIELDS = {
    name.lower(): name
    for name in (
        "CS", "Computer Science", "Software Engineering", "Electrical Engineering",
        "AI", "Artificial Intelligence", "Data Science", "Cyber Security",
        "Business Administration",
    )
}
_FIELDS_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _CANONICAL_FIELDS.values()), key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_CITIES_RE = re.compile(
    r"\b(Islamabad|Rawalpindi|Lahore|Karachi|Peshawar|Multan|Faisalabad|"
    r"Abbottabad|Attock|Wah|Sahiwal|Vehari|Kamra)\b",
    re.IGNORECASE,
)
# A preference is saved only when one of these cues comes shortly before the city
# or field ("I prefer Islamabad", "I want to study CS"), or a strong cue follows it
# ("Islamabad is my preferred city").
_CITY_CUE_RE = re.compile(
    r"\b(?:prefer\w*|would\s+like|i['\u2019]d\s+like|like\s+to\s+(?:study|live)"
    r"|want\s+to\s+(?:study|live|go|join|be)|wish\s+to\s+study|plan\s+to\s+study"
    r"|study(?:ing)?|live|living|based|cit(?:y|ies)\s*(?:is|are|:)|interested\s+in"
    r"|choice\s*(?:is|:)|favou?rite)\b",
    re.IGNORECASE,
)
_FIELD_CUE_RE = re.compile(
    r"\b(?:prefer\w*|would\s+like|i['\u2019]d\s+like|(?:want|like|wish|plan)\s+to\s+study"
    r"|study(?:ing)?|major(?:ing)?\s+in|degree\s+in|interested\s+in"
    r"|fields?\s*(?:is|are|:)|choice\s*(?:is|:)|favou?rite)\b",
    re.IGNORECASE,
)
_TRAILING_CUE_RE = re.compile(r"\b(?:prefer\w*|choice|favou?rite)\b", re.IGNORECASE)
_NEGATED_BEFORE_RE = re.compile(
    r"\b(?:instead\s+of|rather\s+than|except|remove|drop)\s*$"
    r"|(?:\b(?:not|no\s+longer|never)|n['\u2019]t)(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)
_NEGATED_AFTER_RE = re.compile(r"^\s*(?:any\s*more|no\s+longer)\b", re.IGNORECASE)
# Explicit wording that replaces the saved list instead of adding to it.
_REPLACE_CUE_RE = re.compile(
    r"\b(?:actually|instead|rather|change[ds]?|switch\w*|replace[ds]?|update[ds]?|now"
    r"|only)\b",
    re.IGNORECASE,
)
_PART1_MENTION_RE = re.compile(rf"(?<!\w)(?:{_PART1_LABEL})(?!\w)", re.IGNORECASE)
_BUDGET_RE = re.compile(
    r"\b(?:budget|afford)\b[^\d\n\-\u2212]{0,40}?([-\u2212]\s*)?(\d[\d,]*(?:\.\d+)?)\s*"
    r"(k|thousand|lac|lacs|lakh|lakhs|million)?\b",
    re.IGNORECASE,
)
_BUDGET_MULTIPLIERS = {
    "k": 1_000, "thousand": 1_000, "lac": 100_000, "lacs": 100_000,
    "lakh": 100_000, "lakhs": 100_000, "million": 1_000_000,
}
_SCORE_FIELDS = (
    ("Matric", "matric_obtained", "matric_total"),
    ("FSc", "fsc_obtained", "fsc_total"),
    ("Entry-test", "entry_test_obtained", "entry_test_total"),
)


def _to_float(value: str) -> float:
    return float(value.replace("\u2212", "-"))


def _labelled_scores(text: str, label: str) -> list[tuple[float, float, int, int]]:
    """Return (obtained, total, start, end) for every score tied to ``label``."""
    pattern = re.compile(
        rf"(?<!\w)(?:{label})(?!\w){_GAP}{_SCORE}"
        rf"|{_SCORE}\s+in\s+(?:the\s+)?(?<!\w)(?:{label})(?!\w)",
        re.IGNORECASE,
    )
    scores: list[tuple[float, float, int, int]] = []
    for match in pattern.finditer(text):
        obtained, total = (
            (match.group(1), match.group(2))
            if match.group(1) is not None
            else (match.group(3), match.group(4))
        )
        scores.append((_to_float(obtained), _to_float(total), match.start(), match.end()))
    return scores


def _obtained_only_scores(text: str, label: str) -> list[tuple[float, int, int]]:
    """Return (obtained, start, end) for "NET is actually 150": a label and marks, no total."""
    pattern = re.compile(
        rf"(?<!\w)(?:{label})(?!\w)\s*(?:(?:score|marks|result)\s*)?"
        rf"(?:(?:is|was|=|:)\s*)?(?:(?:actually|now|only)\s*)?{_NUMBER}"
        rf"(?![\d.]|\s*(?:/|out\s+of|%|percent)|{_NOT_A_MARK_UNIT})",
        re.IGNORECASE,
    )
    found = []
    for match in pattern.finditer(text):
        number = match.group(1)
        if re.fullmatch(r"(?:19|20)\d\d", number):
            continue  # a year such as "NET 2026", not marks
        found.append((_to_float(number), match.start(), match.end()))
    return found


def _score_issue(label: str, obtained: float, total: float) -> str | None:
    if total <= 0:
        return f"{label} total must be greater than 0 (you wrote {obtained:g}/{total:g})."
    if obtained < 0:
        return f"{label} marks {obtained:g}/{total:g} look wrong: marks cannot be negative."
    if obtained > total:
        return (
            f"{label} marks {obtained:g}/{total:g} look wrong: obtained marks "
            "cannot be more than the total."
        )
    return None


def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _is_question_sentence(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or bool(_QUESTION_START.match(sentence))


def _sentences(text: str) -> list[str]:
    # "F.Sc." would otherwise end a sentence and separate the label from its marks.
    text = re.sub(r"\bf\.\s?sc\b\.?", "FSc", text, flags=re.IGNORECASE)
    return [part for part in _SENTENCE_SPLIT.split(text) if part and part.strip()]


def _word_count(text: str) -> int:
    return len(re.findall(r"[\w']+", text))


def _preference_mentions(
    sentence: str, value_re: re.Pattern[str], cue_re: re.Pattern[str]
) -> tuple[list[str], list[str]]:
    """Return (stated, negated) values from one personal statement sentence."""
    stated: list[str] = []
    negated: list[str] = []
    cues = list(cue_re.finditer(sentence))
    for match in value_re.finditer(sentence):
        before = sentence[:match.start()]
        after = sentence[match.end():]
        if _NEGATED_BEFORE_RE.search(before) or _NEGATED_AFTER_RE.search(after):
            negated.append(match.group(1))
            continue
        cue_before = any(
            cue.end() <= match.start() and _word_count(sentence[cue.end():match.start()]) <= 5
            for cue in cues
        )
        cue_after = any(
            cue.start() >= match.end() and _word_count(sentence[match.end():cue.start()]) <= 4
            for cue in _TRAILING_CUE_RE.finditer(sentence)
        )
        if cue_before or cue_after:
            stated.append(match.group(1))
    return stated, negated


def _resolve_unlabelled_score(
    existing: StudentProfile,
    previous_updates: Sequence[str],
    total: float,
    taken: dict[str, Any],
) -> tuple[str, str, str] | None:
    """Find the one saved score an unlabelled correction such as "Actually 150/200" fixes."""
    candidates = [
        field for field in _SCORE_FIELDS
        if field[1] not in taken
        and getattr(existing, field[1]) is not None
        and getattr(existing, field[2]) == total
    ]
    if len(candidates) > 1:
        candidates = [field for field in candidates if field[1] in previous_updates]
    return candidates[0] if len(candidates) == 1 else None


def _extract_profile_updates(
    text: str,
    existing: StudentProfile | None = None,
    previous_updates: Sequence[str] = (),
) -> tuple[dict[str, Any], list[str]]:
    """Extract only the profile facts the student states about themselves.

    Returns ``(payload, issues)``. Values that fail validation are left out of the
    payload, so earlier valid values stay. Nothing is guessed: a score needs its
    total, an unlabelled score must match exactly one saved result and come with
    a correction cue, and an informational question ("Do you accept FSc Part-1?",
    "What is the fee for Islamabad campus?") changes nothing. A preference list in
    the payload is the complete new list: stated values are added, values the
    student rejects ("not Islamabad") are removed, and explicit wording such as
    "actually" or "instead" replaces the saved list.
    """
    existing = existing or StudentProfile()
    payload: dict[str, Any] = {}
    issues: list[str] = []

    sentences = _sentences(text)
    # Marks and budgets count in statements and in questions about the student
    # ("Can you calculate my aggregate with NET 150/200?"), not in general questions.
    fact_sentences = [
        s for s in sentences if not _is_question_sentence(s) or _FIRST_PERSON.search(s)
    ]
    statements = [s for s in fact_sentences if not _is_question_sentence(s)]
    personal_statements = [s for s in statements if _FIRST_PERSON.search(s)]
    facts = "\n".join(fact_sentences)
    correction = bool(_CORRECTION_CUE.search(text))

    def take(label: str, obtained_key: str, total_key: str,
             obtained: float, total: float) -> bool:
        issue = _score_issue(label, obtained, total)
        if issue:
            issues.append(issue)
            return False
        payload[obtained_key] = obtained
        payload[total_key] = total
        return True

    part1_scores = _labelled_scores(facts, _PART1_LABEL)
    if part1_scores:
        obtained, total, *_ = part1_scores[-1]
        if take("FSc Part-1", "fsc_obtained", "fsc_total", obtained, total):
            payload["fsc_part1_only"] = True
        facts = _blank_spans(facts, [(s[2], s[3]) for s in part1_scores])
    elif _PART1_MENTION_RE.search(facts):
        payload["fsc_part1_only"] = True
        issues.append(
            "You mentioned an FSc Part-1 result but I could not read the marks. "
            "Please share them with the Part-1 total, for example 480/550."
        )

    matric_scores = _labelled_scores(facts, _MATRIC_LABEL)
    if matric_scores:
        obtained, total, *_ = matric_scores[-1]
        take("Matric", "matric_obtained", "matric_total", obtained, total)

    fsc_scores = _labelled_scores(facts, _FSC_LABEL)
    if fsc_scores and "fsc_obtained" not in payload and not part1_scores:
        obtained, total, *_ = fsc_scores[-1]
        if take("FSc", "fsc_obtained", "fsc_total", obtained, total):
            payload["fsc_part1_only"] = False

    test_scores = [
        (score, test_type)
        for test_type, label in _TEST_LABELS
        for score in _labelled_scores(facts, label)
    ]
    if test_scores:
        (obtained, total, *_), test_type = max(test_scores, key=lambda item: item[0][2])
        if take("Entry-test", "entry_test_obtained", "entry_test_total", obtained, total):
            if test_type:
                payload["entry_test_type"] = test_type

    labelled_spans = [
        (s[2], s[3])
        for label in (_MATRIC_LABEL, _FSC_LABEL, *(lbl for _, lbl in _TEST_LABELS))
        for s in _labelled_scores(facts, label)
    ]
    remaining = _blank_spans(facts, labelled_spans)

    # "My NET is actually 150": a labelled correction without a total keeps the
    # saved total only when that result was saved before and a correction is stated.
    statement_remaining = "\n".join(
        line for line in remaining.split("\n") if not _is_question_sentence(line)
    )
    obtained_only_specs = [
        ("Matric", "matric_obtained", "matric_total", _MATRIC_LABEL, None),
        ("FSc", "fsc_obtained", "fsc_total", _FSC_LABEL, None),
        *(("Entry-test", "entry_test_obtained", "entry_test_total", lbl, test_type or "")
          for test_type, lbl in _TEST_LABELS),
    ]
    for label, obtained_key, total_key, pattern, test_type in obtained_only_specs:
        if obtained_key in payload:
            continue
        found = _obtained_only_scores(statement_remaining, pattern)
        if not found:
            continue
        obtained = found[-1][0]
        saved_total = getattr(existing, total_key)
        same_test = test_type is None or test_type in ("", existing.entry_test_type)
        if (
            correction and same_test and saved_total is not None
            and getattr(existing, obtained_key) is not None
        ):
            display = "FSc Part-1" if label == "FSc" and existing.fsc_part1_only else label
            take(display, obtained_key, total_key, obtained, saved_total)
        else:
            name = _TEST_DISPLAY.get(test_type or "", label) if test_type is not None else label
            issues.append(
                f"Please give your {name} marks together with the total, for example "
                + ("150/200." if label == "Entry-test" else "990/1100.")
            )

    unlabelled = [
        (_to_float(m.group(1)), _to_float(m.group(2)))
        for m in _UNLABELLED_SCORE_RE.finditer(remaining)
    ]
    if len(unlabelled) > 1:
        issues.append(
            "I found marks without a name. Please name each result, for example "
            "'Matric 990/1100' or 'NET 150/200'."
        )
    elif unlabelled:
        obtained, total = unlabelled[0]
        field = (
            _resolve_unlabelled_score(existing, previous_updates, total, payload)
            if correction else None
        )
        if field is None:
            example = "FSc" if total >= 500 else "NET"
            issues.append(
                f"Which result is {obtained:g}/{total:g}: Matric, FSc or the entry test? "
                f"Please name it, for example '{example} {obtained:g}/{total:g}'."
            )
        else:
            label, obtained_key, total_key = field
            if label == "FSc" and existing.fsc_part1_only:
                label = "FSc Part-1"
            take(label, obtained_key, total_key, obtained, total)

    for field_name, value_re, cue_re, canonical in (
        ("preferred_fields", _FIELDS_RE, _FIELD_CUE_RE,
         lambda value: _CANONICAL_FIELDS[value.lower()]),
        ("preferred_cities", _CITIES_RE, _CITY_CUE_RE, lambda value: value.title()),
    ):
        stated: list[str] = []
        negated: list[str] = []
        replace = False
        for sentence in personal_statements:
            positive, negative = _preference_mentions(sentence, value_re, cue_re)
            stated += [canonical(value) for value in positive]
            negated += [canonical(value) for value in negative]
            if (positive or negative) and _REPLACE_CUE_RE.search(sentence):
                replace = True
        stated = list(dict.fromkeys(stated))
        rejected = {value.lower() for value in negated} - {value.lower() for value in stated}
        current = list(getattr(existing, field_name))
        if replace and stated:
            new_list = stated
        else:
            kept = [value for value in current if value.lower() not in rejected]
            new_list = list(dict.fromkeys([*kept, *stated]))
        if stated or rejected:
            payload[field_name] = new_list

    budget = _BUDGET_RE.search(facts)
    if budget:
        amount = _to_float(budget.group(2).replace(",", ""))
        multiplier = _BUDGET_MULTIPLIERS.get((budget.group(3) or "").lower(), 1)
        if budget.group(1):
            issues.append("Your budget cannot be negative. Please share it as a positive amount.")
        else:
            payload["max_annual_budget_pkr"] = int(round(amount * multiplier))
    return payload, issues


def _profile_issues(profile: StudentProfile) -> tuple[StudentProfile, list[str]]:
    """Strictly validate a supplied or saved profile; invalid marks are not used.

    The schema accepts any float, so 1200/1100 typed in the sidebar would otherwise
    reach the merit tools. Each invalid pair is cleared and explained instead.
    """
    data = profile.model_dump()
    issues: list[str] = []
    for label, obtained_key, total_key in _SCORE_FIELDS:
        obtained, total = data[obtained_key], data[total_key]
        if obtained is None:
            continue
        if total is None:
            issue = f"{label} marks {obtained:g} have no total."
        else:
            if label == "FSc" and data["fsc_part1_only"]:
                label = "FSc Part-1"
            issue = _score_issue(label, obtained, total)
        if issue:
            data[obtained_key] = None
            issues.append(f"{issue} I did not use these marks; please correct them.")
    budget = data["max_annual_budget_pkr"]
    if budget is not None and budget < 0:
        data["max_annual_budget_pkr"] = None
        issues.append("The annual budget cannot be negative; please correct it.")
    if not issues:
        return profile, []
    return StudentProfile.model_validate(data), issues


def _llm_profile_updates(existing: StudentProfile, text: str) -> dict[str, Any]:
    """Optional LLM extraction, used only when the deterministic parser found nothing."""
    try:
        extracted = _invoke_with_provider_fallback(
            lambda provider: provider.with_structured_output(StudentProfile),
            [
                SystemMessage(content=(
                    "Extract only student facts explicitly mentioned in the newest "
                    "message. Leave every other field empty."
                )),
                HumanMessage(content=(
                    f"Current profile: {existing.model_dump_json()}\n"
                    f"Student message: {text}"
                )),
            ],
            stage="profile extraction",
        )
        if extracted is None:
            return {}
        if not isinstance(extracted, StudentProfile):
            extracted = StudentProfile.model_validate(extracted)
    except OpenAIError as error:
        _handle_provider_failure(error)
        return {}
    except (ValueError, TypeError, RuntimeError):
        return {}

    updates: dict[str, Any] = {}
    for name, field in StudentProfile.model_fields.items():
        value = getattr(extracted, name)
        default = field.get_default(call_default_factory=True)
        if value is not None and value != default:
            updates[name] = value
    for label, obtained_key, total_key in _SCORE_FIELDS:
        obtained = updates.get(obtained_key)
        total = updates.get(total_key, getattr(existing, total_key))
        if obtained is not None and (total is None or _score_issue(label, obtained, total)):
            updates.pop(obtained_key, None)
            updates.pop(total_key, None)
    budget = updates.get("max_annual_budget_pkr")
    if budget is not None and budget < 0:
        updates.pop("max_annual_budget_pkr")
    for name in ("preferred_fields", "preferred_cities"):
        if name in updates:  # the LLM only adds preferences; it never drops saved ones
            updates[name] = list(dict.fromkeys([*getattr(existing, name), *updates[name]]))
    return updates


def _merge_profile(existing: StudentProfile, updates: dict[str, Any]) -> StudentProfile:
    """Overwrite exactly the fields in ``updates`` and keep every other saved field.

    Preference lists in ``updates`` are already the complete new lists.
    """
    merged = {**existing.model_dump(), **updates}
    # Full validation (model_copy would skip it).
    return StudentProfile.model_validate(merged)


def _latest_human_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content if isinstance(message.content, str) else ""
    return ""


def _has_personal_statement(text: str) -> bool:
    return any(
        _FIRST_PERSON.search(sentence) and not _is_question_sentence(sentence)
        for sentence in _sentences(text)
    )


def extract_profile_node(state: AgentState) -> AgentState:
    """Apply facts from the newest student message only; earlier facts stay unless corrected."""
    existing, issues = _profile_issues(state.get("student_profile") or StudentProfile())
    text = _latest_human_text(state.get("messages", []))
    # The previous turn's updated fields help resolve "Actually 150/200".
    previous_updates = state.get("profile_updates", [])

    updates, message_issues = _extract_profile_updates(text, existing, previous_updates)
    issues += message_issues
    if not updates and not issues and LLM is not None and _has_personal_statement(text):
        updates = _llm_profile_updates(existing, text)

    try:
        merged = _merge_profile(existing, updates)
    except ValueError:
        merged, updates = existing, {}
        issues.append("I could not save those details; please re-enter them.")
    return {
        "student_profile": merged,
        "profile_updates": sorted(updates),
        "profile_issues": issues,
    }


SYSTEM_PROMPT = """You are AdmitGuide, an admissions counselor.
- Answer prospectus questions only by calling search_prospectus; citations you
  write yourself are never accepted.
- If best evidence is missing or unsupported, return exactly: Not found in prospectus.
- Never calculate merit manually; use the deterministic calculate_merit_tool.
- Ask for missing matric, FSc, entry-test, preferences, or budget values.
- Decline out-of-scope questions.
- Never promise or guarantee admission.
"""


_UNIVERSITY_PATTERNS = (
    ("NUST", re.compile(r"\bnust\b", re.I)),
    ("FAST-NUCES", re.compile(r"\bfast\b|\bnuces\b", re.I)),
    ("COMSATS", re.compile(r"\bcomsats\b|\bcui\b", re.I)),
    ("Air University", re.compile(r"\bair\s+university\b|\bau\b", re.I)),
)
_UNIVERSITY_FOR_TEST = {
    "NET": "NUST", "NU": "FAST-NUCES", "NTS_NAT": "COMSATS", "AU_CBT": "Air University",
}
_TEST_DISPLAY = {"NET": "NET", "NU": "NU test", "NTS_NAT": "NTS-NAT", "AU_CBT": "AU CBT"}
_REQUIRED_TEST = {university: test for test, university in _UNIVERSITY_FOR_TEST.items()}
_HELP_TEXT = (
    "I can calculate aggregates with the deterministic merit formulas and answer "
    "questions from the university prospectus evidence for NUST, FAST-NUCES, "
    "COMSATS and Air University."
)


def _format_percent(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _mentioned_university(lowered: str) -> str | None:
    found = [
        (match.start(), name)
        for name, pattern in _UNIVERSITY_PATTERNS
        if (match := pattern.search(lowered))
    ]
    return min(found)[1] if found else None


def _is_aggregate_request(lowered: str) -> bool:
    if re.search(r"\baggregate\b", lowered):
        return True
    return bool(re.search(r"\bmerit\b", lowered)) and not re.search(
        r"closing merit|merit list|merit cut|last merit|historical merit|cut-?off", lowered
    )


def _is_question(text: str) -> bool:
    return "?" in text or bool(re.match(
        r"\s*(?:what|which|where|how|tell me|do you|did i|can you|could you|show)\b",
        text, re.I,
    ))


def _score_text(obtained: float | None, total: float | None) -> str:
    return f"{obtained:g}/{total:g}" if obtained is not None and total is not None else "not given"


def _profile_summary(profile: StudentProfile) -> str:
    fsc_label = "FSc Part-1" if profile.fsc_part1_only else "FSc"
    test_label = _TEST_DISPLAY.get(profile.entry_test_type or "", "Entry test")
    lines = [
        f"- Matric: {_score_text(profile.matric_obtained, profile.matric_total)}",
        f"- {fsc_label}: {_score_text(profile.fsc_obtained, profile.fsc_total)}",
        f"- {test_label}: {_score_text(profile.entry_test_obtained, profile.entry_test_total)}",
        f"- Preferred fields: {', '.join(profile.preferred_fields) or 'not given'}",
        f"- Preferred cities: {', '.join(profile.preferred_cities) or 'not given'}",
        "- Annual budget: "
        + (f"PKR {profile.max_annual_budget_pkr:,}" if profile.max_annual_budget_pkr is not None
           else "not given"),
    ]
    return "\n".join(lines)


def _memory_reply(text: str, profile: StudentProfile) -> str | None:
    """Answer questions about facts the student already gave, from saved state only."""
    lowered = text.lower()
    if not _is_question(text) or not re.search(
        r"\b(?:did i|have i|i gave|i told|i said|i mentioned|i entered|saved|remember"
        r"|my profile|what (?:is|are|was|were) my)\b",
        lowered,
    ):
        return None
    if re.search(r"\bcit(?:y|ies)\b", lowered):
        cities = ", ".join(profile.preferred_cities)
        return (f"You told me your preferred city is {cities}." if cities
                else "You have not told me a preferred city yet.")
    if re.search(r"\b(?:field|fields|subject|discipline|programme preference)\b", lowered):
        fields = ", ".join(profile.preferred_fields)
        return (f"You told me your preferred field is {fields}." if fields
                else "You have not told me a preferred field yet.")
    if re.search(r"\b(?:budget|afford)\b", lowered):
        budget = profile.max_annual_budget_pkr
        return (f"You told me your maximum annual budget is PKR {budget:,}." if budget is not None
                else "You have not told me an annual budget yet.")
    return f"Here is the profile I have saved for you:\n{_profile_summary(profile)}"


def _percentage_reply(lowered: str, profile: StudentProfile) -> str | None:
    if not re.search(r"\bpercent(?:age)?\b", lowered) or _is_aggregate_request(lowered):
        return None
    targets = []
    if re.search(r"\bmatric|\bssc\b", lowered):
        targets.append(("Matric", profile.matric_obtained, profile.matric_total))
    if re.search(r"\bf\.?sc\b|\bhssc\b|\bintermediate\b", lowered):
        targets.append(("FSc", profile.fsc_obtained, profile.fsc_total))
    if re.search(r"\b(?:entry test|test|net|nu|nts|nat|cbt)\b", lowered):
        targets.append(("Entry-test", profile.entry_test_obtained, profile.entry_test_total))
    if not targets:
        return None
    lines = []
    for label, obtained, total in targets:
        try:
            value = calculate_percentage(obtained, total, label)
        except MeritValidationError:
            lines.append(f"I don't have valid {label} marks yet. Please share them with the total.")
            continue
        lines.append(f"Your {label} percentage is {_format_percent(value)} ({obtained:g}/{total:g}).")
    return "\n".join(lines)


def _friendly_merit_error(university: str, raw: str) -> str:
    """Turn a merit-tool error into a student-facing message without the agent retry hint."""
    detail = raw.strip()
    for prefix in ("Merit calculation failed:", "Programme ranking failed:"):
        if detail.startswith(prefix):
            detail = detail[len(prefix):].strip()
    detail = detail.split(" No value was guessed")[0].strip()
    detail = detail.replace("the student's", "your")
    return (
        f"I couldn't calculate your {university} aggregate. {detail} "
        "Please check or correct this information and ask again."
    )


def _aggregate_reply(lowered: str, profile: StudentProfile) -> str:
    university = _mentioned_university(lowered) or _UNIVERSITY_FOR_TEST.get(
        profile.entry_test_type or ""
    )
    if university is None:
        return ("Which university should I calculate the aggregate for: NUST, "
                "FAST-NUCES, COMSATS or Air University?")
    required_test = _TEST_DISPLAY[_REQUIRED_TEST[university]]
    missing = []
    if profile.matric_obtained is None:
        missing.append("Matric marks (e.g. 990/1100)")
    if profile.fsc_obtained is None:
        missing.append("FSc Part-1 marks with total" if profile.fsc_part1_only
                       else "FSc marks (e.g. 990/1100)")
    if profile.entry_test_obtained is None or profile.entry_test_total is None:
        missing.append(f"{required_test} score with total")
    if missing:
        return f"To calculate your {university} aggregate I still need: {', '.join(missing)}."
    result = calculate_merit_tool.invoke({"university": university, "profile": profile.model_dump()})
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        return f"{university} aggregate: {float(result):.2f}%"
    return _friendly_merit_error(university, str(result))


def _deterministic_reply(
    text: str,
    profile: StudentProfile,
    updates: list[str],
    issues: list[str],
) -> str | None:
    """Replies that must not depend on an LLM: safety, validation, arithmetic, memory."""
    lowered = text.lower()
    if requests_admission_promise(text):
        return ADMISSION_REFUSAL
    if issues:
        saved = f"\n\nI saved the other details:\n{_profile_summary(profile)}" if updates else ""
        return "Please check these details:\n" + "\n".join(f"- {i}" for i in issues) + saved
    percentage = _percentage_reply(lowered, profile)
    if percentage:
        return percentage
    if _is_aggregate_request(lowered):
        return f"{_aggregate_reply(lowered, profile)}\n\n{NON_BINDING_DISCLAIMER}"
    memory = _memory_reply(text, profile)
    if memory:
        return memory
    if updates and not _is_question(text) and not _is_recommendation_request(lowered):
        return f"Thanks, I saved your details:\n{_profile_summary(profile)}"
    return None


def router_agent_node(state: AgentState) -> AgentState:
    """Answer deterministic intents locally, otherwise ask the LLM or search the prospectus."""
    messages = state.get("messages", [])
    text = _latest_human_text(messages)
    lowered = text.lower()
    profile = state.get("student_profile") or StudentProfile()

    reply = _deterministic_reply(
        text, profile, state.get("profile_updates", []), state.get("profile_issues", [])
    )
    if reply is not None:
        return {"messages": [AIMessage(content=reply)], "reply_kind": "deterministic"}
    if _is_recommendation_request(lowered):
        return {"reply_kind": "recommend"}
    if _is_explicit_prospectus_question(text):
        # The student's own question goes straight to retrieval; the model is not
        # asked to choose or reword the search for a clear prospectus question.
        return {"messages": [_search_call(text, _mentioned_university(lowered))],
                "reply_kind": "tool"}

    if LLM is not None:
        try:
            response = _invoke_with_provider_fallback(
                lambda provider: provider.bind_tools(BOUND_TOOLS),
                [SystemMessage(content=SYSTEM_PROMPT), *messages],
                stage="routing",
            )
            if isinstance(response, AIMessage):
                if any(call.get("name") == "recommend_programmes_tool"
                       for call in response.tool_calls):
                    # Candidate data written by the model is discarded: recommendations
                    # are built only from the source-verified catalog.
                    return {"reply_kind": "recommend"}
                if response.tool_calls:
                    return {"messages": [_with_saved_profile(response, profile)],
                            "reply_kind": "tool"}
                if str(response.content).rstrip().endswith("?"):
                    # A question back to the student; facts always come from retrieval.
                    return {"messages": [response], "reply_kind": "llm"}
        except OpenAIError as error:
            _handle_provider_failure(error)
        except (ValueError, TypeError, RuntimeError):
            pass

    # Deterministic local fallback keeps the graph usable without provider credentials.
    personal_assessment = re.search(
        r"\b(?:am i|i am|i'm|my)\b.{0,40}\b(?:eligib\w*|chances?)\b"
        r"|\brecommend\w*\b.{0,40}\b(?:me|for me)\b"
        r"|\b(?:can|could|should) i (?:get|apply)\b",
        lowered,
    )
    if personal_assessment and (
        profile.matric_obtained is None
        or profile.fsc_obtained is None
        or profile.entry_test_obtained is None
    ):
        return {"messages": [AIMessage(content=(
            "Please share your matric marks, FSc marks, and entry-test score "
            "(with totals) so I can assess options accurately."
        ))], "reply_kind": "deterministic"}
    if re.fullmatch(r"\s*(?:hi|hello|hey|salam|assalam[- ]?o[- ]?alaikum)\W*", lowered):
        return {"messages": [AIMessage(content=_HELP_TEXT)], "reply_kind": "deterministic"}

    # Closed world: every other question is answered only from retrieved evidence.
    return {"messages": [_search_call(text, _mentioned_university(lowered))],
            "reply_kind": "tool"}


def _search_call(text: str, university: str | None) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "search_prospectus",
        "args": {"query": text, "university": university},
        "id": "search_prospectus",
        "type": "tool_call",
    }])


_ADMISSIONS_TERM_RE = re.compile(
    r"\b(?:fees?|tuition|charges?|deposit|dues|eligib\w*|criteria|requirements?|required"
    r"|minimum|admissions?|apply|application|tests?|exam|NET|NTS|NAT|CBT|SAT|ACT"
    r"|programmes?|programs?|degrees?|BS|BBA|scholarships?|hostels?|campus(?:es)?|seats"
    r"|merit|deadlines?|schedule|credit\s+hours?|semesters?|documents?|refund)\b",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|which|how|when|where|who|why|does|do|is|are|can|could|tell|explain"
    r"|list|state|summari[sz]e|describe|show|give)\b",
    re.IGNORECASE,
)


def _is_explicit_prospectus_question(text: str) -> bool:
    """A question that names a supported university and an admissions subject."""
    return bool(
        _mentioned_university(text.lower())
        and _ADMISSIONS_TERM_RE.search(text)
        and ("?" in text or _QUESTION_START_RE.match(text))
    )


def _with_saved_profile(response: AIMessage, profile: StudentProfile) -> AIMessage:
    """Replace any profile the LLM wrote into a tool call with the validated saved one.

    The model may not invent or alter marks: merit and ranking tools always see the
    profile that extract_profile_node validated.
    """
    calls = []
    for call in response.tool_calls:
        args = dict(call.get("args") or {})
        if "profile" in args:
            args["profile"] = profile.model_dump()
        calls.append({**call, "args": args})
    return AIMessage(content=response.content, tool_calls=calls, id=response.id)


SUMMARY_MESSAGE_NAME = "grounded_summary"
SYNTHESIS_PROMPT = """You answer a student's admissions question using only the prospectus passages given below.
Rules:
- Use only facts written in the passages. Do not add fees, marks, dates, percentages, programmes or policies that are not stated there.
- End every sentence that states a fact with the citation of its passage in square brackets, copied exactly from the passage header, for example [NUST_Fees_2026.pdf, Page 1]. Use no other citations.
- Copy numbers exactly as written in the passages.
- If the passages do not answer the question, reply with exactly: Not found in prospectus.
- Never promise or guarantee admission.
- At most 120 words, plain text, no headings."""


# Some models write citations in full-width brackets and use non-breaking hyphens
# or spaces. They are mapped to plain characters before the summary is checked.
_MODEL_TEXT_MAP = str.maketrans({
    "\u3010": "[", "\u3011": "]", "\uff3b": "[", "\uff3d": "]",
    "\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " ",
})


def _normalize_model_text(text: str) -> str:
    return text.translate(_MODEL_TEXT_MAP)


def _message_text(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        ).strip()
    return str(content or "").strip()


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def grounded_summary_node(state: AgentState) -> AgentState:
    """Summarize this turn's verified retrieval evidence with the LLM, if one is configured.

    Runs after the tools. Without an LLM, or without verified evidence, it adds
    nothing and the guardrail returns the extractive passages or the fallback.
    The guardrail validates the summary before it can reach the student.
    """
    if LLM is None:
        return {}
    turn = _current_turn(state.get("messages", []))
    tool_messages = [m for m in turn if isinstance(m, ToolMessage)]
    if not tool_messages:
        return {}
    last = tool_messages[-1]
    if last.name != "search_prospectus" or getattr(last, "status", "") == "error":
        return {}
    verified = _verified_evidence(str(last.content))
    if verified is None:
        return {}
    passages, _citations = verified
    question = _latest_human_text(turn)
    if is_sensitive_topic(question):
        return {}  # sensitive facts are quoted, never paraphrased; no model call needed
    try:
        response = _invoke_with_provider_fallback(
            lambda provider: provider,
            [
                SystemMessage(content=SYNTHESIS_PROMPT),
                HumanMessage(content=f"Question: {question}\n\nPassages:\n\n{passages}"),
            ],
            stage="summary",
        )
    except OpenAIError as error:
        _handle_provider_failure(error)
        return {}
    except (ValueError, TypeError, RuntimeError):
        return {}
    text = _normalize_model_text(_message_text(response))
    if not text:
        return {}
    return {"messages": [AIMessage(content=text, name=SUMMARY_MESSAGE_NAME)]}


_NUMBER_TOKEN_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_AMOUNT_RE = re.compile(
    r"(?i)(pkr|rs\.?|rupees|usd|us\$|\$)\s*(\d[\d,]*(?:\.\d+)?)"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(pkr|rs\b|rupees|usd)"
)
_PERCENT_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*(?:%|percent)")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9])|\n+")


def _norm_number(token: str) -> str:
    value = token.replace(",", "").rstrip(".")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value


def _currency(word: str) -> str:
    return "usd" if word.lower() in {"usd", "us$", "$"} else "pkr"


def _amounts(text: str) -> set[tuple[str, str]]:
    found = set()
    for match in _AMOUNT_RE.finditer(text):
        word, number = (match.group(1), match.group(2)) if match.group(1) else (
            match.group(4), match.group(3))
        found.add((_currency(word), _norm_number(number)))
    return found


def _facts_supported(sentence: str, passage_text: str) -> bool:
    """Every number, amount and percentage in ``sentence`` is written in ``passage_text``."""
    numbers = {_norm_number(t) for t in _NUMBER_TOKEN_RE.findall(sentence)}
    passage_numbers = {_norm_number(t) for t in _NUMBER_TOKEN_RE.findall(passage_text)}
    percents = {_norm_number(p) for p in _PERCENT_RE.findall(sentence)}
    passage_percents = {_norm_number(p) for p in _PERCENT_RE.findall(passage_text)}
    return (
        numbers <= passage_numbers
        and _amounts(sentence) <= _amounts(passage_text)
        and percents <= passage_percents
    )


def _passages_by_citation(passages: str) -> dict[str, str]:
    by_citation: dict[str, str] = {}
    for citation, body in _SOURCE_PASSAGE_RE.findall(passages):
        by_citation[citation] = by_citation.get(citation, "") + "\n" + body
    return by_citation


def _validated_summary(
    summary: str, passages: str, evidence: list[str]
) -> tuple[str, list[str]] | None:
    """Accept an LLM summary only if it is fully grounded in this turn's evidence.

    Returns (answer, citations), the exact fallback when the model found no answer,
    or None to fall back to the extractive passages. Every sentence that states a
    fact must cite verified evidence, and its numbers, amounts (PKR/Rs/USD) and
    percentages must be written in the passages it cites.
    """
    text = summary.strip()
    if text.rstrip(".").strip().lower() == FALLBACK.rstrip(".").lower():
        return FALLBACK, []
    by_citation = _passages_by_citation(passages)
    all_cited: list[str] = []
    for sentence in (part.strip() for part in _SENTENCE_END_RE.split(text)):
        if not sentence:
            continue
        cited = [_canonical_citation(*m) for m in CITATION_LIKE_RE.findall(sentence)]
        if not cited:
            if re.search(r"\d", sentence) or len(re.findall(r"\w+", sentence)) > 3:
                return None  # an uncited factual sentence
            continue
        if any(c not in evidence or c not in by_citation for c in cited):
            return None
        claim = CITATION_LIKE_RE.sub(" ", sentence)
        if not _facts_supported(claim, "\n".join(by_citation[c] for c in cited)):
            return None
        all_cited += cited
    if not all_cited:
        return None
    return text, list(dict.fromkeys(all_cited))


_RECOMMENDATION_RE = re.compile(
    r"\brecommend\w*\b"
    r"|\bsuggest\w*\b.{0,30}\b(?:programmes?|programs?|degrees?|universit(?:y|ies)|options)\b"
    r"|\b(?:which|what)\b.{0,40}\b(?:programmes?|programs?|degrees?|universit(?:y|ies))\b"
    r".{0,30}\b(?:should|can|could)\s+i\b"
    r"|\bmy (?:programme |program )?options\b|\bshortlist\b",
    re.IGNORECASE,
)
MAX_LISTED_OPTIONS = 8
_NO_CLOSING_MERIT = (
    "No historical closing merit is published in the available documents, so no "
    "chance tier is given."
)


def _is_recommendation_request(lowered: str) -> bool:
    return bool(_RECOMMENDATION_RE.search(lowered))


def _quote(excerpt: Any) -> str:
    return f'{excerpt.label}: "{excerpt.text}" {excerpt.citation}'


def _fee_lines(entry: CatalogEntry, budget: int | None) -> list[str]:
    if not entry.fees:
        return ["Fee: not found in the documents for this programme."]
    lines = []
    for fee in entry.fees:
        lines.append(f"Fee: PKR {fee.amount_pkr:,} {fee.unit} ({fee.description}).")
    lines.append(_quote(entry.fees[0].excerpt))
    annual = entry.annual_fee_pkr()
    if budget is not None:
        if annual is None:
            units = " / ".join(dict.fromkeys(fee.unit for fee in entry.fees))
            lines.append(
                f"Budget fit unknown: the fee is stated {units}, not per year, and is "
                "not converted."
            )
        elif annual <= budget:
            lines.append(f"Within your stated budget of PKR {budget:,} per year.")
        else:
            lines.append(f"Above your stated budget of PKR {budget:,} per year.")
    return lines


def _aggregate_status(universities: list[str], profile: StudentProfile) -> tuple[list[str], list[str]]:
    """Deterministic aggregate per university, plus requests for missing or wrong marks."""
    lines, asks = [], []
    for university in universities:
        try:
            lines.append(f"{university}: {calculate_merit(university, profile):.2f}% "
                         "(project merit formula)")
        except MeritValidationError as error:
            lines.append(f"{university}: not calculated. {error}")
            test = _REQUIRED_TEST.get(university.replace(" (AU)", ""))
            if profile.matric_obtained is None or profile.fsc_obtained is None:
                asks.append("your Matric and FSc marks (obtained and total)")
            elif test and profile.entry_test_type != test:
                asks.append(f"your {_TEST_DISPLAY[test]} score (obtained and total) for {university}")
            elif profile.entry_test_obtained is None:
                asks.append(f"your {_TEST_DISPLAY.get(test or '', 'entry-test')} score and total")
    return lines, list(dict.fromkeys(asks))


def build_programme_options(
    text: str, profile: StudentProfile
) -> tuple[str, list[ProgramRecommendation], list[str], list[ProgrammeCard]]:
    """Programme options from the verified catalog only, assessed deterministically.

    Returns (reply, ranked recommendations, citations, display cards). A programme
    is ranked only against a cited historical closing merit; every other matching
    programme is unassessed with the reason, and no tier is invented for it.
    """
    university = _mentioned_university(text.lower())
    entries, notes = select_entries(verified_catalog(), profile, university)
    if not entries:
        reason = " ".join(notes) or "No verified programme evidence matches this request."
        return (f"{reason} I can only suggest programmes that the university documents list.",
                [], [], [])

    report = assess_programmes(profile, [to_candidate(entry) for entry in entries])
    by_key = {entry_key(entry): entry for entry in entries}
    cities = [c.strip().casefold() for c in profile.preferred_cities if c.strip()]
    budget = profile.max_annual_budget_pkr
    citations: list[str] = []

    def describe(entry: CatalogEntry) -> list[str]:
        lines = [_quote(entry.programme)]
        if entry.campus_evidence:
            lines.append(_quote(entry.campus_evidence))
        lines += _fee_lines(entry, budget)
        lines += [_quote(excerpt) for excerpt in entry.eligibility]
        lines += list(entry.notes)
        citations.extend(excerpt.citation for excerpt in entry.excerpts())
        return lines

    universities = list(dict.fromkeys(entry.university for entry in entries))
    aggregate_lines, asks = _aggregate_status(universities, profile)
    parts = ["Programme options from the university documents (verified catalog):"]
    parts += notes
    parts.append("Your aggregates:\n" + "\n".join(f"- {line}" for line in aggregate_lines))

    if report.ranked:
        ranked_lines = []
        for position, rec in enumerate(report.ranked, start=1):
            entry = by_key[(rec.university, rec.program_name, rec.campus)]
            detail = "\n".join(f"   - {line}" for line in describe(entry))
            ranked_lines.append(
                f"{position}. {rec.university}, {rec.program_name} ({rec.campus}): "
                f"{rec.eligibility_tier}, aggregate {rec.calculated_aggregate:.2f}% vs "
                f"historical closing merit {rec.historical_closing_merit:g}% "
                f"{rec.citation}\n{detail}"
            )
        parts.append("Compared with a cited historical closing merit:\n" + "\n".join(ranked_lines))

    reasons = {entry_key_of(item.programme): item.reason for item in report.unassessed}
    unassessed = sorted(
        (by_key[entry_key_of(item.programme)] for item in report.unassessed),
        key=lambda e: (not any(c in e.campus.casefold() for c in cities),
                       entries.index(e)),
    )
    cards = [card_from_entry(by_key[entry_key_of(rec)], profile, rec) for rec in report.ranked]
    cards += [
        card_from_entry(entry, profile, reason=(
            NO_CUTOFF_REASON if entry.closing_merit is None else reasons[entry_key(entry)]))
        for entry in unassessed
    ]
    if unassessed:
        shown = unassessed[:MAX_LISTED_OPTIONS]
        option_lines = []
        for position, entry in enumerate(shown, start=1):
            detail = "\n".join(f"   - {line}" for line in describe(entry))
            option_lines.append(f"{position}. {entry.university}, {entry.program_name} "
                                f"({entry.campus})\n{detail}")
        more = len(unassessed) - len(shown)
        tail = (f"\n{more} more matching programmes; name a university or field to narrow "
                "the list." if more > 0 else "")
        parts.append(f"Unassessed options. {_NO_CLOSING_MERIT}\n" + "\n".join(option_lines) + tail)

    if asks:
        parts.append("To calculate the missing aggregates, please share " + "; ".join(asks) + ".")
    reply = "\n\n".join(parts)
    return reply, list(report.ranked), list(dict.fromkeys(citations)), cards


def entry_key_of(programme: ProgramRecommendation) -> tuple[str, str, str]:
    return (programme.university, programme.program_name, programme.campus)


def recommendation_node(state: AgentState) -> AgentState:
    """Recommend programmes from verified catalog evidence and the saved profile.

    Model-written candidate data never reaches this node; the router discards it.
    """
    text = _latest_human_text(state.get("messages", []))
    profile = state.get("student_profile") or StudentProfile()
    try:
        reply, ranked, citations, cards = build_programme_options(text, profile)
    except (MeritValidationError, ValueError) as error:
        logger.warning("Recommendation failed: %s", type(error).__name__)
        reply, ranked, citations, cards = (
            "I couldn't build programme options from the saved profile. Please check "
            "your marks and preferences.", [], [], [])
    return {
        "messages": [AIMessage(content=reply)],
        "latest_recommendations": ranked,
        "latest_citations": citations,
        "latest_programme_cards": [card.to_dict() for card in cards],
    }


# Topics where a paraphrase can keep every number right and still change the
# meaning (whose fee, which criterion, which year). Answers on these topics are
# exact sentences from the verified passages, never a model's paraphrase.
_CONTEXT_TOPIC_RE = re.compile(
    r"\bfees?\b|\btuition\b|\bcharges?\b|\bdues\b|\beligib|\bcriteri|\brequire"
    r"|\bminimum\b|\bmerit\b|\baggregate\b|\bclosing\b|\bcut-?off\b|\bmarks\b|%",
    re.IGNORECASE,
)
_QUOTE_STOPWORDS = frozenset({
    "what", "which", "does", "the", "and", "for", "are", "with", "from", "that", "this",
    "your", "about", "tell", "there", "have", "their", "will", "into", "say", "says",
    "please", "cite", "exact", "source", "page", "give", "show", "list", "much", "many",
    "how", "when", "where", "who", "why", "can", "could", "should", "would", "need",
    "explain", "describe", "state", "summarise", "summarize", "university", "universities",
    "prospectus", "evidence", "retrieved", "only", "using", "its", "is", "of", "in", "to",
    "a", "an", "do", "me", "my", "i", "per", "entry", "test", "tests",
}) | frozenset(UNIVERSITY_NAME_TERMS)
# Units that state something (a rule, an amount, an option) rather than a heading.
_STATEMENT_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|can|must|will|shall|should|may|has|have|need|needs"
    r"|remains?|offers?|appear|required|requires?|apply|payable|charged|contribute)\b"
)
# No sentence break after these abbreviations ("Rs. 12,000", "w.e.f. Fall").
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Rs\.)(?<!No\.)(?<!e\.g\.)(?<!i\.e\.)(?<!w\.e\.f\.)(?<!Engg\.)(?<!Dr\.)"
    r"(?<=[.!?;])\s+(?=[A-Z0-9(])|(?<=:-)\s+|(?<=:)\s+(?=[A-Z])"
)
MAX_QUOTES = 5
MAX_QUOTE_CHARS = 420


def is_sensitive_topic(text: str) -> bool:
    """Fees, eligibility, requirements and merit: facts shown only in exact wording."""
    return bool(_CONTEXT_TOPIC_RE.search(text))


WRAP_LINE_CHARS = 60


def _passage_sentences(body: str) -> list[str]:
    """Sentences and table rows of one passage.

    A long PDF line that ends without punctuation is a wrapped sentence and is
    joined to the next line; short lines (table rows, headings) stay separate.
    """
    units: list[str] = []
    current = ""
    for raw in body.splitlines():
        line = re.sub(r"\s{2,}", " ", raw).strip()
        if not line:
            continue
        current = f"{current} {line}".strip() if current else line
        if len(line) < WRAP_LINE_CHARS or line.endswith((".", ":", ";", "!", "?", ":-")):
            units.append(current)
            current = ""
    if current:
        units.append(current)
    sentences: list[str] = []
    for unit in units:
        parts = _SENTENCE_SPLIT_RE.split(unit)
        sentences += [part.strip() for part in parts if len(part.strip()) > 2]
    return sentences


def _introduces_next(sentence: str) -> bool:
    return sentence.rstrip().endswith((":", ":-", "following", "as follows"))


def _clip(sentence: str, terms: list[re.Pattern[str]]) -> str:
    """A long sentence (often a table run) is cut to a window around its first match."""
    if len(sentence) <= MAX_QUOTE_CHARS:
        return sentence
    starts = [m.start() for t in terms for m in [t.search(sentence)] if m]
    centre = min(starts) if starts else 0
    start = max(0, centre - MAX_QUOTE_CHARS // 2)
    end = min(len(sentence), start + MAX_QUOTE_CHARS)
    return ("…" if start else "") + sentence[start:end].strip() + ("…" if end < len(sentence) else "")


def _question_excerpts(question: str, passages: str) -> list[str]:
    """Verbatim sentences that answer ``question``, each with its citation.

    Short subject terms (NET, fee, CBT, ...) weigh 3, other question words 1. A
    sentence is kept when it scores at least 60% of the best one. A sentence that
    is introduced by the one before it ("... submitting the following scores:-")
    keeps that introduction, so a figure never loses the condition it belongs to.
    """
    domain = _domain_patterns(question, frozenset(UNIVERSITY_NAME_TERMS))
    words = {
        _stem(w) for w in re.findall(r"[a-z]{3,}", question.lower())
        if w not in _QUOTE_STOPWORDS
    }
    word_patterns = [re.compile(rf"(?i)\b{re.escape(w)}") for w in words]
    # (score, order, citation, quote, intro, continuation)
    scored: list[tuple[int, int, str, str, str, str]] = []
    order = 0
    for citation, body in _SOURCE_PASSAGE_RE.findall(passages):
        sentences = _passage_sentences(body)
        for index, sentence in enumerate(sentences):
            score = 3 * sum(bool(p.search(sentence)) for p in domain)
            score += sum(bool(p.search(sentence)) for p in word_patterns)
            if len(sentence) > 300:
                score -= 2  # long runs are usually page layout, not a statement
            if sentence.isupper():
                score -= 3  # a heading names a topic but states nothing
            elif not _STATEMENT_RE.search(sentence):
                score -= 1
            previous = sentences[index - 1] if index else ""
            following = sentences[index + 1] if index + 1 < len(sentences) else ""
            intro = previous if _introduces_next(previous) else ""
            continuation = following if _introduces_next(sentence) else ""
            scored.append((score, order, citation, sentence, intro, continuation))
            order += 1
    if not scored:
        return []
    best = max(item[0] for item in scored)
    if best < 2:
        return []
    keep = [item for item in scored if item[0] >= max(2, 0.6 * best)]
    keep = sorted(sorted(keep, key=lambda item: -item[0])[:MAX_QUOTES], key=lambda item: item[1])
    quotes = []
    for _score, _order, citation, sentence, intro, continuation in keep:
        text = " ".join(_clip(part, domain) for part in (intro, sentence, continuation) if part)
        quotes.append(f'"{text}" {citation}')
    return list(dict.fromkeys(quotes))


def _quoted_answer(question: str, passages: str) -> tuple[str, list[str]] | None:
    """An answer made only of exact sentences from the verified passages."""
    quotes = _question_excerpts(question, passages)
    if not quotes:
        return None
    citations = list(dict.fromkeys(m.group(0) for q in quotes for m in [QUOTE_CITATION_RE.search(q)] if m))
    body = "\n".join(f"- {quote}" for quote in quotes)
    table_row = any(
        len(_NUMBER_TOKEN_RE.findall(q)) >= 2 and not _STATEMENT_RE.search(q) for q in quotes
    )
    note = ("\n\nSome lines are table rows; open the source evidence to read the column "
            "headings with them." if table_row else "")
    return ("Exact wording from the prospectus (no paraphrase for fees, eligibility "
            f"and merit):\n{body}{note}"), citations


QUOTE_CITATION_RE = re.compile(r"\[[^\[\]\n]+, Page [^\]\n]+\]$")


tool_node = ToolNode(BOUND_TOOLS)


def route_after_router(state: AgentState) -> str:
    if state.get("reply_kind") == "recommend":
        return "recommendation_node"
    messages = state.get("messages", [])
    if messages:
        latest = messages[-1]
        if isinstance(latest, AIMessage) and getattr(latest, "tool_calls", None):
            return "tools"
    return "safety_guardrail_node"


_SOURCE_PASSAGE_RE = re.compile(
    r"Source: (\[[^\[\]\n]+\])\n(.*?)(?=\n\nSource: \[|\Z)", re.DOTALL
)
_ELIGIBILITY_TOPIC_RE = re.compile(
    r"\bmerit\b|\baggregate\b|\beligib|\brecommend|\bchances?\b", re.IGNORECASE
)


def _canonical_citation(source: str, page: str) -> str:
    return f"[{source.strip()}, Page {page.strip()}]"


def _verified_evidence(output: str) -> tuple[str, list[str]] | None:
    """Return (passages, citations) from one search_prospectus output, or None.

    Only passages whose citation is well formed (.pdf or .txt, positive page) and
    listed by the retriever are kept. Empty, malformed or "found": false output
    gives None, which becomes the exact fallback.
    """
    try:
        parsed = json.loads(output)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or parsed.get("found") is not True:
        return None
    context, listed = parsed.get("answer_context"), parsed.get("citations")
    if not isinstance(context, str) or not isinstance(listed, list):
        return None
    listed_set = {c for c in listed if isinstance(c, str) and is_valid_citation(c)}
    passages: list[str] = []
    citations: list[str] = []
    for citation, body in _SOURCE_PASSAGE_RE.findall(context):
        if citation in listed_set and body.strip():
            passages.append(f"Source: {citation}\n{body.strip()}")
            if citation not in citations:
                citations.append(citation)
    return ("\n\n".join(passages), citations) if passages else None


def _checked_llm_answer(answer: str, evidence: set[str]) -> tuple[str, list[str]]:
    """Accept LLM text only when every citation it gives is in this turn's evidence.

    Uncited LLM text is accepted only as a question back to the student; a
    factual answer without verified evidence becomes the exact fallback.
    """
    cited = [_canonical_citation(*m) for m in CITATION_LIKE_RE.findall(answer)]
    if cited:
        if all(c in evidence and is_valid_citation(c) for c in cited):
            return answer, list(dict.fromkeys(cited))
        return FALLBACK, []
    if answer.rstrip().endswith("?"):
        return answer, []
    return FALLBACK, []


def safety_guardrail_node(state: AgentState) -> AgentState:
    """Ground the answer in this turn's evidence, scrub promises, attach the disclaimer.

    Only messages from the current turn are inspected, so tool output from an
    earlier turn can never become this turn's answer. Deterministic replies
    (merit, memory, validation) pass through unchanged.
    """
    messages = state.get("messages", [])
    latest_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        0,
    )
    turn_messages = messages[latest_user_index:]
    current_text = _latest_human_text(turn_messages)

    draft = ""
    for message in reversed(turn_messages):
        if isinstance(message, AIMessage) and message.content:
            draft = str(message.content)
            break

    call_args: dict[str, dict[str, Any]] = {}
    for message in turn_messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                call_args[call.get("id") or ""] = call.get("args", {})
    tool_messages = [m for m in turn_messages if isinstance(m, ToolMessage)]

    evidence: dict[str, None] = {}
    for message in tool_messages:
        if message.name == "search_prospectus" and getattr(message, "status", "") != "error":
            verified = _verified_evidence(str(message.content))
            if verified:
                evidence.update(dict.fromkeys(verified[1]))

    citations: list[str] = []
    if tool_messages:
        last = tool_messages[-1]
        output = str(last.content or "")
        failed = getattr(last, "status", "") == "error"
        university = str(call_args.get(last.tool_call_id, {}).get("university") or "University")
        if last.name == "calculate_merit_tool":
            try:
                if failed:
                    raise ValueError(output)
                answer = f"{university} aggregate: {float(output):.2f}%"
            except ValueError:
                answer = _friendly_merit_error(
                    university, output if output.strip() and not failed
                    else "The calculation did not return a result."
                )
        elif last.name == "recommend_programmes_tool":
            # No cited candidate builder exists yet, so ranking output is never shown.
            answer = (
                "I couldn't rank programmes from the supplied evidence. "
                + output.split(":", 1)[-1].split(" No value was guessed")[0].strip()
                if output.startswith("Programme ranking failed:")
                else FALLBACK
            )
        else:
            verified = None if failed else _verified_evidence(output)
            answer, citations = verified if verified else (FALLBACK, [])
            summary = next(
                (m for m in turn_messages
                 if isinstance(m, AIMessage) and m.name == SUMMARY_MESSAGE_NAME),
                None,
            )
            quoted = _quoted_answer(current_text, verified[0]) if verified else None
            if verified and is_sensitive_topic(current_text):
                # Fees, eligibility and merit: exact sentences, never a paraphrase.
                if quoted:
                    answer, citations = quoted
            elif verified and summary is not None:
                checked = _validated_summary(_message_text(summary), *verified)
                if checked is None:
                    logger.warning("LLM summary failed grounding checks; using the passages.")
                    if quoted:
                        answer, citations = quoted
                elif checked[0] == FALLBACK:
                    # The retriever found verified passages on this subject; show their
                    # exact wording instead of discarding them.
                    logger.warning("Model found no answer in verified passages; quoting them.")
                    if quoted:
                        answer, citations = quoted
                elif is_sensitive_topic(checked[0]):
                    if quoted:
                        answer, citations = quoted
                else:
                    answer, citations = checked
            elif quoted:
                answer, citations = quoted
    elif state.get("reply_kind") == "recommend":
        answer = draft
        citations = [c for c in state.get("latest_citations", []) if is_valid_citation(c)]
    elif state.get("reply_kind") == "llm":
        answer, citations = _checked_llm_answer(draft, set(evidence))
    else:
        answer = draft

    if not answer.strip():
        answer = FALLBACK

    guarantee_request = requests_admission_promise(current_text)
    recommendations = (
        list(state.get("latest_recommendations", []))
        if state.get("reply_kind") == "recommend" else []
    )
    if guarantee_request or implies_admission_promise(answer):
        answer, citations, recommendations = ADMISSION_REFUSAL, [], []

    eligibility_topic = bool(
        _ELIGIBILITY_TOPIC_RE.search(current_text) or _ELIGIBILITY_TOPIC_RE.search(answer)
    )
    # The exact fallback is returned alone, never with a disclaimer appended.
    if (
        answer != FALLBACK
        and (eligibility_topic or guarantee_request)
        and "non-binding" not in answer.lower()
    ):
        answer = f"{answer.rstrip()}\n\n{NON_BINDING_DISCLAIMER}"

    profile = state.get("student_profile") or StudentProfile()
    return {
        "latest_citations": citations,
        # Recommendations are per turn: only this turn's recommendation node sets them.
        "latest_recommendations": recommendations,
        "messages": [AIMessage(content=answer)],
        "student_profile": profile,
    }


def build_graph() -> Any:
    """Compile the graph with InMemorySaver for Member 4 and local CLI use."""
    builder = StateGraph(AgentState)
    builder.add_node("extract_profile_node", extract_profile_node)
    builder.add_node("router_agent_node", router_agent_node)
    builder.add_node("tools", tool_node)
    builder.add_node("grounded_summary_node", grounded_summary_node)
    builder.add_node("recommendation_node", recommendation_node)
    builder.add_node("safety_guardrail_node", safety_guardrail_node)
    builder.add_edge(START, "extract_profile_node")
    builder.add_edge("extract_profile_node", "router_agent_node")
    builder.add_conditional_edges(
        "router_agent_node",
        route_after_router,
        {
            "tools": "tools",
            "recommendation_node": "recommendation_node",
            "safety_guardrail_node": "safety_guardrail_node",
        },
    )
    builder.add_edge("recommendation_node", "safety_guardrail_node")
    builder.add_edge("tools", "grounded_summary_node")
    builder.add_edge("grounded_summary_node", "safety_guardrail_node")
    builder.add_edge("safety_guardrail_node", END)
    # Our own Pydantic models are stored in the checkpoint; allow exactly these.
    serde = JsonPlusSerializer(allowed_msgpack_modules=[
        ("src.schemas", "StudentProfile"),
        ("src.schemas", "ProgramRecommendation"),
    ])
    return builder.compile(checkpointer=InMemorySaver(serde=serde))


GRAPH = build_graph()


@dataclass(frozen=True)
class TurnDetails:
    """What one turn used, for display. Not part of the shared schema.

    ``model_status`` says whether a model answered, which one, or why the turn
    was local. ``evidence`` holds (citation, passage) pairs for the citations
    returned this turn; ``programme_cards`` holds this turn's programme options.
    """

    model_status: str
    model_events: tuple[str, ...]
    local_fallback: bool
    evidence: tuple[tuple[str, str], ...]
    programme_cards: tuple[ProgrammeCard, ...]


def model_readiness() -> str:
    """Configured model state before any turn, for the page header."""
    if llm_disabled():
        return "Offline mode (ADMITGUIDE_OFFLINE=1): local deterministic answers"
    if not LLM_PROVIDERS:
        return "No model key configured: local deterministic answers"
    if LLM is None:
        return "Model switched off after a permanent provider error: local answers"
    name = next((n for n, _ in LLM_PROVIDERS if n not in _UNUSABLE_PROVIDERS), LLM_PROVIDERS[0][0])
    return f"{name} ({provider_model(name)}) preferred; deterministic paths need no model"


def _model_status(events: list[tuple[str, str, str]]) -> tuple[str, bool]:
    used = [(stage, name) for stage, name, outcome in events if outcome == "ok"]
    failed = [(stage, name, outcome) for stage, name, outcome in events if outcome != "ok"]
    if used:
        names = list(dict.fromkeys(name for _, name in used))
        stages = ", ".join(dict.fromkeys(stage for stage, _ in used))
        label = " / ".join(f"{n} ({provider_model(n)})" if provider_model(n) else n
                           for n in names)
        suffix = f"; {len(failed)} failed attempt(s) before" if failed else ""
        return f"Answered with {label}: {stages}{suffix}", False
    if failed:
        stage, name, outcome = failed[-1]
        return f"Local fallback: {name} {outcome} during {stage}", True
    if LLM is None and LLM_PROVIDERS and not llm_disabled():
        return "Local fallback: model switched off after a permanent provider error", True
    return "Local deterministic answer (no model call this turn)", False


def _turn_evidence(messages: list[BaseMessage], citations: list[str]) -> tuple[tuple[str, str], ...]:
    turn = _current_turn(messages)
    outputs = [m for m in turn if isinstance(m, ToolMessage) and m.name == "search_prospectus"]
    if not outputs or not citations:
        return ()
    verified = _verified_evidence(str(outputs[-1].content))
    if not verified:
        return ()
    by_citation = _passages_by_citation(verified[0])
    return tuple((c, by_citation[c].strip()) for c in citations if c in by_citation)


def run_counselor_turn_with_details(
    user_message: str,
    thread_id: str,
    profile: StudentProfile | None = None,
) -> tuple[CounselorResponse, TurnDetails]:
    """Like run_counselor_turn, plus what the turn used (model, evidence, cards)."""
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"thread_id": thread_id},
    }
    inputs: dict[str, Any] = {"messages": [HumanMessage(content=user_message)]}
    if profile is not None:
        if not isinstance(profile, StudentProfile):
            raise TypeError("profile must be a StudentProfile.")
        inputs["student_profile"] = profile
    events: list[tuple[str, str, str]] = []
    token = _TURN_EVENTS.set(events)
    try:
        result = GRAPH.invoke(inputs, config=config)
    finally:
        _TURN_EVENTS.reset(token)
    profile = result.get("student_profile") or StudentProfile()
    # The guardrail always writes this turn's final message last; reading only that
    # message means a failed turn can never return an earlier turn's answer.
    messages = result.get("messages", [])
    final = messages[-1] if messages else None
    answer = str(final.content) if isinstance(final, AIMessage) and final.content else FALLBACK
    # Only citations the guardrail verified against this turn's evidence are returned.
    citations = list(dict.fromkeys(result.get("latest_citations", [])))

    recommendations = result.get("latest_recommendations", [])
    disclaimer_attached = "non-binding" in answer.lower()
    response = CounselorResponse(
        reply_markdown=answer,
        updated_profile=profile,
        recommendations=recommendations,
        citations=citations,
        safety_disclaimer_attached=disclaimer_attached,
    )
    recommend_turn = result.get("reply_kind") == "recommend" and answer != ADMISSION_REFUSAL
    cards = tuple(
        ProgrammeCard.from_dict(card) for card in result.get("latest_programme_cards", [])
    ) if recommend_turn else ()
    status, local_fallback = _model_status(events)
    details = TurnDetails(
        model_status=status,
        model_events=tuple(f"{stage}: {name} {outcome}" for stage, name, outcome in events),
        local_fallback=local_fallback,
        evidence=_turn_evidence(messages, citations),
        programme_cards=cards,
    )
    return response, details


def run_counselor_turn(
    user_message: str,
    thread_id: str,
    profile: StudentProfile | None = None,
) -> CounselorResponse:
    """Public UI entrypoint. State is persisted per thread_id by InMemorySaver.

    ``profile`` is optional. The UI passes its sidebar profile so that manual
    edits reach the agent; facts in ``user_message`` are applied on top of it.
    Without it, the profile saved for ``thread_id`` is used.
    """
    return run_counselor_turn_with_details(user_message, thread_id, profile)[0]
