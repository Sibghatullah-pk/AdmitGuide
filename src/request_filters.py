"""What a student's message asks for: spelling, universities, fields and locations.

Everything here is deterministic and is used in offline and live mode alike, so
the text reply and the programme cards always come from the same filters.

A location is either a constraint ("Recommend programmes in Islamabad": other
cities are excluded) or a preference ("I prefer Islamabad": Islamabad first,
other cities shown as labelled alternatives).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

# --- Spelling -----------------------------------------------------------------

# Words whose misspelling would hide the student's intent. Only words of six or
# more letters that start with the same letter are corrected.
_INTENT_WORDS = (
    "aggregate", "calculate", "recommend", "recommendation", "programmes", "programs",
    "eligibility", "eligible", "criteria", "requirement", "requirements", "university",
    "universities", "admission", "admissions", "tuition", "percentage", "semester",
    "guarantee", "islamabad", "rawalpindi", "karachi", "lahore", "peshawar", "multan",
    "faisalabad", "abbottabad", "comsats",
)
# Real words that are close to an intent word and must stay as written.
_KEEP_WORDS = frozenset({
    "programme", "program", "programming", "programmer", "calculator", "calculation",
    "calculated", "calculating", "recommended", "recommending", "recommends", "aggregates",
    "percentages", "semesters", "criterion", "required", "admitted", "guaranteed",
    "guarantees", "university's", "legible", "sultan",
})
_SPELLING_CUTOFF = 0.8
_WORD_RE = re.compile(r"[A-Za-z]{6,}")


def correct_spelling(text: str) -> str:
    """Correct misspelled intent words ("agreegate" -> "aggregate"); leave the rest."""

    def fix(match: re.Match[str]) -> str:
        word = match.group(0)
        lowered = word.lower()
        if lowered in _INTENT_WORDS or lowered in _KEEP_WORDS:
            return word
        candidates = [w for w in _INTENT_WORDS if w[0] == lowered[0]]
        close = difflib.get_close_matches(lowered, candidates, n=1, cutoff=_SPELLING_CUTOFF)
        if not close:
            return word
        return close[0].capitalize() if word[0].isupper() else close[0]

    return _WORD_RE.sub(fix, text)


# --- Universities ---------------------------------------------------------------

UNIVERSITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("NUST", re.compile(r"\bnust\b", re.I)),
    ("FAST-NUCES", re.compile(r"\bfast\b|\bnuces\b", re.I)),
    ("COMSATS", re.compile(r"\bcomsats\b|\bcui\b", re.I)),
    ("Air University", re.compile(r"\bair\s+university\b|\bau\b", re.I)),
)

# --- Programme fields -------------------------------------------------------------

# Canonical name -> wording. Names the catalog does not cover are listed too, so a
# request for them is answered with "no verified match" instead of being ignored.
# School subjects (maths, physics, chemistry) count only as "BS/in/study X", so "FSc with
# physics" is not read as a programme.
FIELD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern)) for name, pattern in (
        ("computer science", r"(?i:\bcomputer\s+sciences?\b|\bbs\s?cs\b|\bcs\b)"),
        ("software engineering", r"(?i:\bsoftware\s+eng(?:ineering|g)?\b|\bbs\s?se\b)|\bSE\b"),
        ("artificial intelligence", r"(?i:\bartificial\s+intelligence\b|\bai\b)"),
        ("data science", r"(?i:\bdata\s+sciences?\b)"),
        ("cyber security", r"(?i:\bcyber\s*security\b)"),
        ("cyber forensics", r"(?i:\bforensics?\b)"),
        ("cyber psychology", r"(?i:\bcyber\s*psychology\b)"),
        ("information technology", r"(?i:\binformation\s+technology\b)|\b(?:BS)?IT\b"),
        ("bioinformatics", r"(?i:\bbio\s?informatics\b)"),
        ("computer games", r"(?i:\bgam(?:es?|ing)\b)"),
        ("robotics", r"(?i:\brobotics?\b)"),
        ("embedded systems", r"(?i:\bembedded\b)"),
        ("computer engineering", r"(?i:\bcomputer\s+eng(?:ineering|g)?\b)"),
        ("business administration", r"(?i:\bbusiness\s+administration\b|\bbba\b)"),
        ("business analytics", r"(?i:\bbusiness\s+(?:data\s+)?analytics\b)"),
        ("financial technology", r"(?i:\bfin\s?tech\b|\bfinancial\s+technolog(?:y|ies)\b)"),
        ("business", r"(?i:\bbusiness\b(?!\s+(?:administration|(?:data\s+)?analytics)\b))"),
        ("accounting", r"(?i:\baccounting\b|\bfinance\b)"),
        ("electrical engineering", r"(?i:\belectrical\b|\belectronics?\b(?!\s+and))"),
        ("mechanical engineering", r"(?i:\bmechanical\b)"),
        ("mechatronics engineering", r"(?i:\bmechatronics\b)"),
        ("civil engineering", r"(?i:\bcivil\b)"),
        ("chemical engineering", r"(?i:\bchemical\b)"),
        ("biomedical engineering", r"(?i:\bbiomedical\b)"),
        ("aerospace engineering", r"(?i:\baerospace\b|\bavionics\b)"),
        ("medicine", r"(?i:\bmedicine\b|\bmedical\b|\bmbbs\b)"),
        ("law", r"(?i:\blaw\b|\bllb\b)"),
        ("psychology", r"(?i:(?<!cyber )\bpsychology\b)"),
        ("economics", r"(?i:\beconomics\b)"),
        ("mathematics", r"(?i:\b(?:bs|in|study)\s+math(?:ematics|s)?\b)"),
        ("physics", r"(?i:\b(?:bs|in|study)\s+physics\b)"),
        ("chemistry", r"(?i:\b(?:bs|in|study)\s+chemistry\b)"),
        ("biotechnology", r"(?i:\bbiotech(?:nology)?\b)"),
        ("architecture", r"(?i:\barchitecture\b)"),
        ("english", r"(?i:\benglish\b)"),
        ("international relations", r"(?i:\binternational\s+relations\b)"),
        ("computing", r"(?i:\bcomputing\b)"),
    )
)
_ENGINEERING_RE = re.compile(r"(?i)\bengineering\b")


def mentioned_fields(text: str) -> tuple[str, ...]:
    """Programme fields named in ``text``; plain "engineering" only when nothing narrower is."""
    found = [name for name, pattern in FIELD_PATTERNS if pattern.search(text)]
    if not found and _ENGINEERING_RE.search(text):
        found = ["engineering"]
    return tuple(found)


def field_pattern(name: str) -> re.Pattern[str]:
    for known, pattern in FIELD_PATTERNS:
        if known == name:
            return pattern
    return re.compile(rf"(?i)\b{re.escape(name)}\b")


# --- Locations --------------------------------------------------------------------

CITY_NAMES = (
    "Islamabad", "Rawalpindi", "Lahore", "Karachi", "Peshawar", "Multan", "Faisalabad",
    "Abbottabad", "Attock", "Wah", "Sahiwal", "Vehari", "Kamra", "Quetta", "Gilgit",
    "Risalpur", "Chiniot", "Gujranwala", "Gujrat", "Sialkot", "Hyderabad", "Bahawalpur",
    "Sargodha", "Sukkur", "Kharian", "Shorkot", "Mardan", "Swat", "Taxila", "Jhelum", "Muzaffarabad", "Mirpur",
)
CITY_RE = re.compile(r"\b(" + "|".join(CITY_NAMES) + r")\b", re.IGNORECASE)

# "in X only", "must be in X": a constraint even next to a preference word.
_STRICT_RE = re.compile(r"(?i)\b(?:only|must|strictly|nowhere\s+else)\b")
_SOFT_RE = re.compile(r"(?i)\b(?:prefer\w*|ideally|if\s+possible|favou?rite|choice)\b")
_ASK_RE = re.compile(
    r"(?i)\b(?:recommend\w*|suggest\w*|show|list|find|give|shortlist|which|what"
    r"|programmes?|programs?|degrees?|options|universit(?:y|ies))\b"
)
# The student's own situation or wish, which orders the options without excluding any.
_WISH_RE = re.compile(
    r"(?i)\b(?:i\s+(?:live|am\s+from|am\s+based|want|wish|plan|like|hope)"
    r"|i['\u2019]m\s+(?:from|based|in)|i['\u2019]d\s+like|would\s+like|living|based\s+in"
    r"|interested\s+in)\b"
)
_EXCLUDE_BEFORE_RE = re.compile(
    r"(?i)\b(?:not|except|excluding|outside|avoid|other\s+than|apart\s+from|rather\s+than"
    r"|instead\s+of)(?:\s+(?:in|at|from|for|of|want|any))*\s*$"
    r"|(?:\bnot(?!\s+only)|n['\u2019]t)(?:\s+\w+){0,2}\s*$"
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_RE = re.compile(r"\s*[,;:]\s*|\s+(?:and|but|so|then)\s+", re.IGNORECASE)
_CITY_LIST_ONLY_RE = re.compile(
    r"(?i)^\W*(?:(?:or|in|at)\s+)?(?:" + "|".join(CITY_NAMES) + r")"
    r"(?:\s+or\s+(?:" + "|".join(CITY_NAMES) + r"))*\W*$"
)

RECOMMEND_RE = re.compile(
    r"\brecommend\w*\b"
    r"|\bsuggest\w*\b.{0,40}\b(?:programmes?|programs?|degrees?|universit(?:y|ies)|options)\b"
    r"|\b(?:which|what)\b.{0,40}\b(?:programmes?|programs?|degrees?|universit(?:y|ies))\b"
    r".{0,30}\b(?:should|can|could)\s+i\b"
    r"|\bmy (?:programme |program )?options\b|\bshortlist\b",
    re.IGNORECASE,
)
_LISTING_RE = re.compile(
    r"\b(?:show|list|find|give|which|what|any)\b.{0,60}\b(?:programmes?|programs?|degrees?|options)\b",
    re.IGNORECASE,
)


def is_recommendation_request(text: str) -> bool:
    """A request for programme options, including "show CS programmes in Islamabad"."""
    return bool(RECOMMEND_RE.search(text) or (_LISTING_RE.search(text) and CITY_RE.search(text)))


@dataclass(frozen=True)
class ProgrammeRequest:
    """Filters stated in one message. Empty tuples mean "not stated"."""

    universities: tuple[str, ...] = ()
    excluded_universities: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    cities: tuple[str, ...] = ()  # explicit: every other city is excluded
    excluded_cities: tuple[str, ...] = ()
    preferred_cities: tuple[str, ...] = ()  # order only; alternatives are labelled
    # Explicit "in X" terms that are no known city, field or university. They may be a
    # place or a subject, so nothing is assumed: ``unrecognized`` stops the listing;
    # ``unmatched`` was named next to a known term ("Islamabad or Murree") and is noted.
    unrecognized: tuple[str, ...] = ()
    unmatched: tuple[str, ...] = ()


def _unique(values: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _universities(text: str) -> tuple[list[str], list[str]]:
    wanted, excluded = [], []
    for name, pattern in UNIVERSITY_PATTERNS:
        match = pattern.search(text)
        if match:
            (excluded if _EXCLUDE_BEFORE_RE.search(text[:match.start()]) else wanted).append(name)
    return wanted, excluded


def _location_kind(clause: str, position: int, is_request: bool) -> str:
    """How a place at ``position`` is meant: "explicit", "preferred" or "" (no filter)."""
    if _STRICT_RE.search(clause):
        return "explicit"
    if _SOFT_RE.search(clause):
        return "preferred"
    if is_request and _ASK_RE.search(clause[:position]):
        return "explicit"
    if _WISH_RE.search(clause):
        return "preferred"
    return "explicit" if is_request else ""


def _locations(sentence: str, is_request: bool) -> tuple[list[str], list[str], list[str]]:
    """(explicit, excluded, preferred) cities of one sentence, read clause by clause."""
    explicit: list[str] = []
    excluded: list[str] = []
    preferred: list[str] = []
    targets = {"explicit": explicit, "preferred": preferred}
    previous: list[str] | None = None
    for clause in _CLAUSE_RE.split(sentence):
        cities = list(CITY_RE.finditer(clause))
        if not cities:
            if _SOFT_RE.search(clause) or _ASK_RE.search(clause):
                previous = None
            continue
        if previous is not None and _CITY_LIST_ONLY_RE.match(clause):
            target = previous  # "Islamabad, Lahore or Karachi" continues the list
        else:
            target = targets.get(_location_kind(clause, cities[0].start(), is_request))
        for match in cities:
            city = match.group(1).title()
            if _EXCLUDE_BEFORE_RE.search(clause[:match.start()]):
                excluded.append(city)
            elif target is not None:
                target.append(city)
        previous = target
    return explicit, excluded, preferred


# --- Terms that match no known city, field or university ------------------------------

_PLACE_PREPOSITION_RE = re.compile(
    r"(?i)\b(in|near|around|outside|within|inside|at|from|except|excluding)\s+(?=[A-Za-z])"
)
# After these a lower-case word is rarely a place ("at least", "from the list").
_NEEDS_CAPITAL = frozenset({"at", "from", "except", "excluding"})
_TERM_TOKEN_RE = re.compile(r"[A-Za-z][\w'\u2019&-]*|[^\sA-Za-z]+")
_TERM_LEAD_RE = re.compile(
    r"(?i)^(?:(?:the|a|an|any|all|both|either|city|town|area|region|district|field|subject"
    r"|domain|discipline|of)\s+)+"
)
_TERM_TAIL_RE = re.compile(r"(?i)(?:\s+(?:campus(?:es)?|city|area|region|district|side|field))+$")
_TERM_END = frozenset("""
    for with that who where whose based under because please to on using according if as only is
    are offering having near around outside within at in from programme programmes program programs
    degree degrees course courses option options i we since so but than there then given when by
    not except excluding
""".split())
# Ordinary words after "in"/"within" or before "programmes" that name no place or subject.
_ORDINARY = frozenset("""
    my your our their his her its this that these those which what each every one some few me it
    budget range price limit fee fees cost terms order detail details general particular short brief
    total full line case time future fact list table bullet points simple words urdu roman
    prospectus document documents catalog catalogue database university universities college campus
    campuses city cities area areas region country pakistan home hometown place places nearby
    anywhere somewhere elsewhere other others another more same different
    fall spring summer winter autumn semester semesters session year years month next coming current
    evening morning weekend january february march april may june july august september october
    november december
    fsc ssc hssc matric inter intermediate ics icom alevel alevels olevel olevels levels part marks
    score scores test tests exam exams net nu nts nat cbt sat act ecat mdcat aggregate percentage
    merit pre-engineering pre-medical pre-med pkr rs usd rupees
    recommend recommended suggest show list find give shortlist tell please kindly also and or only
    best good top suitable available affordable cheap cheapest relevant possible matching similar
    new undergraduate graduate postgraduate bachelor bachelors master masters degree study academic
    offered eligible programme programmes program programs options the all any
""".split())
_NAMED_PROGRAMMES_RE = re.compile(
    r"\b((?:[A-Z][a-z]{2,}\s+)+)(?i:campus(?:es)?|programmes?|programs?|degrees?|only)\b"
    r"|\b(?i:only)\s+([A-Z][a-z]{2,})\b"
)


def _is_known_term(term: str) -> bool:
    return bool(CITY_RE.search(term) or mentioned_fields(f"in {term}")
                or any(pattern.search(term) for _name, pattern in UNIVERSITY_PATTERNS))


def _meaningful(term: str) -> str:
    """The part of a term that could name a place or subject; empty for ordinary phrases."""
    term = _TERM_TAIL_RE.sub("", _TERM_LEAD_RE.sub("", f"{term.strip()} ").strip())
    words = term.split()
    if not any(word.lower() in _ORDINARY for word in words):
        return term
    # "my hometown Murree": only a capitalised name counts inside an ordinary phrase.
    return " ".join(w for w in words if w[0].isupper() and w.lower() not in _ORDINARY)


def _terms_after(text: str) -> list[tuple[str, str]]:
    """(connector, term) for "X, Y or Z" at the start of ``text``."""
    terms: list[tuple[str, list[str]]] = [("", [])]
    for token in _TERM_TOKEN_RE.findall(text):
        lowered = token.lower()
        if lowered in {",", "/", "and", "or"}:
            if terms[-1][1]:
                terms.append((lowered, []))
            elif len(terms) > 1:
                terms[-1] = (lowered, [])  # "X, or Y"
            continue
        if len(terms) > 1 and not terms[-1][1] and lowered in {"in", "at", "near"}:
            continue  # "in X or in Y"
        if not token[0].isalpha() or lowered in _TERM_END or len(terms[-1][1]) == 5:
            break
        terms[-1][1].append(token)
    return [(connector, " ".join(words)) for connector, words in terms if words]


def _unknown_terms(sentence: str, is_request: bool) -> tuple[list[str], list[str]]:
    """(unrecognized, unmatched) explicit filter terms of one sentence."""
    unrecognized: list[str] = []
    unmatched: list[str] = []
    for match in _PLACE_PREPOSITION_RE.finditer(sentence):
        before = [m.end() for m in _CLAUSE_RE.finditer(sentence) if m.end() <= match.start()]
        start = before[-1] if before else 0
        after = _CLAUSE_RE.search(sentence, match.end())
        clause = sentence[start:after.start() if after else len(sentence)]
        if _location_kind(clause, match.start() - start, is_request) != "explicit":
            continue
        terms = _terms_after(sentence[match.end():])
        known = any(_is_known_term(term) for _connector, term in terms)
        for index, (connector, term) in enumerate(terms):
            name = _meaningful(term)
            if not name or _is_known_term(term):
                continue
            capital = name[0].isupper()
            if index and not capital and (connector != "or" or " " in name):
                continue  # "in Islamabad and show the fees"
            if not index and not capital and match.group(1).lower() in _NEEDS_CAPITAL:
                continue
            (unmatched if known else unrecognized).append(name)
    for match in _NAMED_PROGRAMMES_RE.finditer(sentence):
        named = (match.group(1) or match.group(2)).strip()
        position = match.start(1) if match.group(1) else match.start(2)
        words = [w for w in named.split() if w.lower() not in _ORDINARY]
        if position == 0 and words and named.split()[0] == words[0]:
            words = words[1:]  # a capital at the start of a sentence says nothing
        if (words and not _is_known_term(named)
                and _location_kind(sentence, position, is_request) == "explicit"):
            unrecognized.append(" ".join(words))
    return unrecognized, unmatched


def parse_programme_request(text: str) -> ProgrammeRequest:
    """Filters a message states explicitly, read from the sentence that asks for options.

    Facts in other sentences ("I prefer Islamabad.") are preferences and come from
    the saved profile. A message with no clear request sentence (the model decided it
    is a recommendation) is read as a whole.
    """
    text = correct_spelling(text)
    sentences = [s for s in _SENTENCE_RE.split(text) if s.strip()]
    asking = [s for s in sentences if is_recommendation_request(s)] or sentences
    explicit: list[str] = []
    excluded: list[str] = []
    preferred: list[str] = []
    unrecognized: list[str] = []
    unmatched: list[str] = []
    for sentence in sentences:
        is_request = sentence in asking
        unknown, beside_known = _unknown_terms(sentence, is_request)
        unrecognized += unknown
        unmatched += beside_known
        here, out, liked = _locations(sentence, is_request)
        explicit += here
        excluded += out
        preferred += liked
    joined = " ".join(asking)
    wanted, not_wanted = _universities(joined)
    if not wanted and not not_wanted:
        wanted, not_wanted = _universities(text)
    return ProgrammeRequest(
        universities=_unique(wanted),
        excluded_universities=_unique(not_wanted),
        fields=mentioned_fields(joined),
        cities=_unique([c for c in explicit if c not in excluded]),
        excluded_cities=_unique(excluded),
        preferred_cities=_unique(preferred),
        unrecognized=_unique([t for t in unrecognized if t not in unmatched]),
        unmatched=_unique(unmatched),
    )
