"""Short, natural answers to student questions, written from verified facts (phase I8).

``answer_from_facts`` handles the questions students ask most: fees, programmes and
campuses, eligibility, the merit formula, dates, test subjects, scholarships and past
closing merits. Sentences are templates filled with values from src.facts, so every
number has a checked excerpt behind it. No model is involved.

It returns None whenever it is not sure: a word it does not know ("hostel", "refundable"),
a university without that fact, or a city where the university has no listed campus. The
agent then searches the documents as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date
from typing import Callable, Iterable, Optional, Sequence

from src.facts import Fact, find_facts
from src.request_filters import (
    CITY_RE,
    FIELD_PATTERNS,
    UNIVERSITY_PATTERNS,
    correct_spelling,
    mentioned_fields,
)
from src.schemas import StudentProfile
from src.sources import DOCUMENT_DIR, read_snapshot, source_line
from src.tools import SCHEMA_FULL_FSC_TOTAL

TEST_NAMES = {"NET": "NET", "NU": "admission test", "NTS_NAT": "NTS test", "AU_CBT": "entry test (CBT)"}
SHORT_NAMES = {"FAST-NUCES": "FAST"}
GROUP_NAMES = {"computing": "BS computing programmes", "engineering": "engineering programmes",
               "business": "BBA and business programmes", "sciences": "science programmes",
               "social": "social science programmes"}
GROUP_HEADINGS = {"computing": "Computing", "engineering": "Engineering", "business": "Business",
                  "sciences": "Sciences", "social": "Social sciences and law"}


@dataclass(frozen=True)
class FactAnswer:
    markdown: str
    citations: tuple[str, ...] = ()
    evidence: tuple[tuple[str, str], ...] = ()  # (citation, excerpt) for the Evidence section
    advisory: bool = False  # the answer is about the student's chances or eligibility
    asks_university: bool = False


@dataclass(frozen=True)
class _Question:
    text: str
    universities: tuple[str, ...]
    fields: tuple[str, ...]
    cities: tuple[str, ...]
    topics: tuple[str, ...]
    profile: StudentProfile
    today: date
    everywhere: bool = False  # "which universities offer ...": all four, briefly

    def has(self, pattern: str) -> bool:
        return bool(re.search(pattern, self.text, re.IGNORECASE))

    @property
    def yes_no(self) -> bool:
        return self.has(r"^\W*(?:does|do|is|are|can|will|has|have)\b")


# What one university's part of an answer says, and the facts it used.
_Part = tuple[str, Sequence[Fact]]

# --- Understanding the question ------------------------------------------------------

_TEST_WORDS = r"\b(?:entry\s*-?\s*test|admission\s+test|tests?|net|cbt|nat|nts|sat)\b"
_FORMULA_RE = re.compile(
    r"\bhow\b.{0,40}\b(?:merit|aggregate)\b.{0,60}\b(?:calculat\w*|comput\w*|determin\w*|work\w*|made)\b"
    r"|\bhow\b.{0,30}\b(?:calculat\w*|comput\w*)\b.{0,30}\b(?:merit|aggregate)\b"
    r"|\b(?:merit|aggregate)\s+(?:formula|criteria|weight\w*|calculation|breakdown)\b"
    r"|\bformula\b|\bweight(?:age|ing)s?\b", re.IGNORECASE)
_CALCULATE_REQUEST_RE = re.compile(
    r"^\W*(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:calculate|compute|work\s+out)\b", re.IGNORECASE)
_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE)) for name, pattern in (
        ("closing_merit", r"\bclosing\s+(?:merits?|percentages?|aggregates?|marks)\b|\blast\s+(?:year\W?s?\s+)?merit\b"
                          r"|\bcut-?offs?\b|\bmerit\b.{0,30}\b(?:close[ds]?|closing)\b|\bhistorical\s+merit\b"
                          r"|\b(?:minimum|required|needed)\s+(?:merit|aggregate)\b"
                          r"|\b(?:merit|aggregate)\s+(?:is\s+)?(?:required|needed)\b"),
        ("scholarship", r"\bscholarships?\b|\bfinancial\s+(?:aid|assistance|support|help)\b|\bloans?\b|\bneed[\s-]based\b"),
        ("schedule", r"\bdeadlines?\b|\b(?:last|closing|final|important|admission)\s+dates?\b|\bdates?\b|\bschedule\b"
                     r"|\bwhen\b|\bmerit\s+lists?\b|\badmissions?\s+(?:still\s+)?(?:open|closed)\b|\bstill\s+(?:open|apply)\b"),
        ("application_fee", r"\b(?:application|processing|registration|entry\s+test|admission\s+test|test|net|cbt|nat)\s+"
                            r"(?:processing\s+)?(?:fees?|charges)\b|\b(?:fees?|costs?|charges?|pay)\b.{0,25}\b(?:to\s+apply|"
                            r"applying|application|entry\s+test|the\s+net|the\s+cbt)\b"),
        ("part1", r"\bpart\W{0,2}(?:1|i|one)\b|\b(?:first|1st)\s+year\b"),
        ("fee", r"\bcheap\w*|\bfees?\b|\btuition\b|\bcosts?\b|\bcharges?\b|\bdues\b|\bexpensive\b"),
        ("test", rf"\b(?:subjects?|pattern|syllabus|mcqs?|negative\s+marking|sections?|composition)\b.{{0,60}}{_TEST_WORDS}"
                 rf"|{_TEST_WORDS}.{{0,60}}\b(?:subjects?|pattern|syllabus|mcqs?|negative\s+marking|sections?|composition)\b"),
        ("eligibility", r"\beligib\w*|\bcriteria\b|\bminimum\b|\bqualif\w*|\b(?:can|could|will)\s+i\s+(?:get|apply)\b"
                        r"|\b(?:admission|entry)\s+requirements?\b|\bsubjects?\b|\bpre-?\s?(?:medical|engineering)\b|\bics\b"),
        ("test", _TEST_WORDS),
        ("eligibility", r"\brequirements?\b|\brequired\b"),
        ("programmes", r"\bprogram(?:me)?s?\b|\bdegrees?\b|\bcourses?\b|\boffer\w*|\bavailable\b|\bteach\w*|\bcampus(?:es)?\b"),
    )
)
_PART_SPLIT_RE = re.compile(r"\s+and\s+(?!finance|security|communication)|[,;?]|\.\s", re.IGNORECASE)
# Spelling correction turns "percent" into "percentage". A minus sign counts only at the
# start of the number ("-15%", not "FSc-70%" or "60-70%").
_PERCENT_RE = re.compile(r"((?:(?<![\w%])[-\u2212\u2013+]\s?)?(?<![\d.])\d+(?:\.\d+)?)\s*(?:%|percent(?:age)?\b)",
                         re.IGNORECASE)

# Words the templates understand. Any other word sends the question to document search,
# so "FAST hostel fee" is never answered with the tuition fee.
_KNOWN_WORDS = frozenset("""
a an the is are was were be been do does did can could would will should shall may might have has had i m im i'm
me my we us you your it its it's this that these those there any some all every each of for to in on at by from
with about into as and or but if so than then also please kindly tell give show know want need get got let what
what's whats which who when where how why many much long say says state list lists explain describe summarize
summarise find information info detail details regarding current currently latest new now today year years
annual annually fall spring session intake cycle official published university universities campus campuses
student students national pakistani local undergraduate bachelor bachelors bachelor's bs be bsc bscs bsse bsai
bsit bba degree degrees programme programmes program programs course courses field evidence prospectus document
documents exact exactly still currently most both between difference compare comparison versus vs like
mathematics maths math physics chemistry biology sat nat-ie nat-ics require requires i ii one 1st first cheap cheaper cheapest affordable
fee fees tuition cost costs charge charges dues expensive price pay pkr rupees rs per semester credit hour hours
structure total first full amount much
eligible eligibility criteria criterion minimum qualification qualify requirement requirements required marks mark
percent percentage fsc hssc ssc matric intermediate inter admission admissions admitted apply applying application
applications enter into join accept accepts accepted science
merit merits aggregates aggregate calculated calculate computed calculation determined formula weightage weighting weight weights
weightings breakdown work works used
deadline deadlines last date dates closing final important schedule open opening close closes closed start starts
end ends late registration register classes begin merit-list
entry test tests exam exams net cbt nat nts nu subject subjects pattern syllabus mcqs mcq questions negative marking
section sections composition included include includes cover covers covered weighting paper
scholarship scholarships financial aid assistance support loan loans need based available offer offers offered
offering provide provides teach teaches main sector percentages score scores
cutoff cut-off cutoffs cut off historical previous past morning evening
international foreign overseas am part parts pre come comes out background result results
processing pre medical pre-medical engineering pre-engineering ics ict computing islamabad's
non-pec pec non e hons
""".split())
# "Which universities offer BS Cyber Security?", "Compare computer science fees".
_EVERY_UNIVERSITY_RE = re.compile(
    r"\b(?:which|what|all|each|every|any)\s+(?:\w+\s+)?universit(?:y|ies)\b|\bcompare\b"
    r"|\bwhere\s+can\s+i\b", re.IGNORECASE)
# An entry test belongs to one university. "NET" must be capitals or "the NET".
_TEST_OWNERS = (
    ("NUST", re.compile(r"\bNET\b|\bthe net\b")),
    ("FAST-NUCES", re.compile(r"\bNU\s+(?i:test|entry|admission)")),
    ("COMSATS", re.compile(r"\bNTS\b|\bNAT\b")),
    ("Air University", re.compile(r"\bCBT\b")),
)
_INTERNATIONAL = r"\b(?:international|foreign|overseas)\b"


def is_formula_question(text: str) -> bool:
    """"How is merit calculated at FAST?": asks for the rule, not for the student's number."""
    if _CALCULATE_REQUEST_RE.search(text):
        return False
    return bool(_FORMULA_RE.search(text)) and not re.search(r"(?i)\bsubjects?\b|\bsections?\b", text)


def _topics(text: str) -> tuple[str, ...]:
    found = []
    for part in _PART_SPLIT_RE.split(text):
        if is_formula_question(part):
            found.append("formula")
            continue
        match = next((name for name, pattern in _TOPICS if pattern.search(part)), None)
        if match:
            found.append(match)
    if not found and is_formula_question(text):
        found = ["formula"]
    found = list(dict.fromkeys(found))
    # "65% in FSc Part-I" is the student's mark, so the minimum answers it, not the rule on
    # Part-I results. "My FSc is 65%" with no other topic asks the same.
    if "part1" in found and _PERCENT_RE.search(text):
        found = list(dict.fromkeys("eligibility" if t == "part1" else t for t in found))
    if not found and states_percentages(text):
        found = ["eligibility"]
    if not found and re.search(r"(?i)\babout\b|\binfo\w*|\bdetails?\b", text) and mentioned_fields(text):
        found = ["programmes", "eligibility", "fee"]  # "Tell me about BS Cyber Security at AU"
    # "eligibility for BS programmes" is one question, not two.
    if len(found) == 2 and "programmes" in found and not re.search(
            r"(?i)\b(?:which|what|list)\b[^,?]{0,40}\bprogram(?:me)?s?\b|\boffer", text):
        found.remove("programmes")
    return tuple(found)


def _unknown_words(text: str) -> list[str]:
    """Words left after universities, cities, programme fields and known words are removed."""
    for _name, pattern in (*UNIVERSITY_PATTERNS, *FIELD_PATTERNS):
        text = pattern.sub(" ", text)
    text = CITY_RE.sub(" ", text)
    words = re.findall(r"[a-z][a-z'\u2019-]*", text.lower().replace("\u2019", "'"))

    def known(word: str) -> bool:
        word = word.strip("'-").removesuffix("'s")
        return not word or word in _KNOWN_WORDS or (
            "-" in word and all(part in _KNOWN_WORDS for part in word.split("-")))  # "NTS-NAT"

    return [w for w in words if not known(w)]


def _parse(text: str, profile: StudentProfile, today: date, university: Optional[str]) -> _Question:
    named = [(m.start(), name) for name, pattern in UNIVERSITY_PATTERNS if (m := pattern.search(text))]
    universities = tuple(name for _start, name in sorted(named))
    if not universities:
        universities = tuple(name for name, pattern in _TEST_OWNERS if pattern.search(text))
    topics = _topics(text)
    # "Pre-engineering" is a student's HSSC group, not the programme asked about.
    fields = mentioned_fields(re.sub(r"(?i)\bpre-?\s?(?:medical|engineering)\b", " ", text))
    everywhere = not universities and bool(_EVERY_UNIVERSITY_RE.search(text)) and (
        "programmes" not in topics or bool(fields))
    if everywhere:
        universities = tuple(name for name, _pattern in _TEST_OWNERS)
    elif not universities and university:
        universities = (university,)
    cities = tuple(dict.fromkeys(m.group(1).title() for m in CITY_RE.finditer(text)))
    return _Question(text, universities, fields, cities, topics, profile, today, everywhere)


# --- Small text helpers ------------------------------------------------------------------

def _name(university: str) -> str:
    return SHORT_NAMES.get(university, university)


def _join(items: Iterable[str], word: str = "and") -> str:
    items = list(items)
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"


def _day(value: str | date, year: bool = True) -> str:
    day = date.fromisoformat(value) if isinstance(value, str) else value
    return f"{day.day} {day:%B %Y}" if year else f"{day.day} {day:%B}"


def _bullets(lines: Iterable[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def _percent(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".") + "%"


# --- Programmes --------------------------------------------------------------------------

def _city_matches(wanted: str, city: str) -> bool:
    return wanted.casefold() in (city.casefold(), *city.casefold().split("-"))


def _cities_of(fact: Fact) -> list[str]:
    return [p["city"] for p in fact.values["places"] if p["city"]]


def _in_cities(fact: Fact, cities: Sequence[str]) -> bool:
    return not cities or any(_city_matches(w, c) for w in cities for c in _cities_of(fact))


def _programmes(university: str, fields: Sequence[str]) -> list[Fact]:
    """Programme facts for the named fields; a degree in exactly that field comes first."""
    facts = find_facts("programme", university)
    if not fields:
        return facts
    chosen: list[Fact] = []
    for wanted in fields:
        if wanted in GROUP_NAMES:
            found = [f for f in facts if f.group == wanted]
        else:
            named = [(f, mentioned_fields(f.programmes[0])) for f in facts]
            found = ([f for f, names in named if names == (wanted,)]
                     or [f for f, names in named if wanted in names])
        chosen += [f for f in found if f not in chosen]
    return chosen


def _names(facts: Iterable[Fact]) -> list[str]:
    return list(dict.fromkeys(f.programmes[0] for f in facts))


def _city_is_known(university: str, cities: Sequence[str]) -> bool:
    known = {c for f in find_facts("programme", university) for c in _cities_of(f)}
    return all(any(_city_matches(w, c) for c in known) for w in cities)


def _campus_phrase(fact: Fact, cities: Sequence[str] = ()) -> str:
    """"SEECS (Islamabad) and NBC (Quetta)", for all its campuses or those in ``cities``."""
    places = [p["campus"] for p in fact.values["places"]
              if not cities or any(_city_matches(w, p["city"]) for w in cities)]
    return _join(f"{p.split(', ')[0]} ({p.split(', ')[1]})" if ", " in p else p for p in places)


_LIST_FILES = {"NUST": "NUST_Web_Programmes.txt", "FAST-NUCES": "FAST_Web_Programmes.txt"}


def _not_listed(university: str, q: _Question) -> Optional[_Part]:
    """"NUST's list has no cyber security": only when its full published list confirms it."""
    file = _LIST_FILES.get(university)
    facts = find_facts("programme", university)
    if file is None or not facts or len(q.fields) != 1 or q.fields[0] in GROUP_NAMES:
        return None
    pattern = next((p for name, p in FIELD_PATTERNS if name == q.fields[0]), None)
    if pattern is None or pattern.search(read_snapshot(DOCUMENT_DIR / file)):
        return None
    if q.everywhere:
        return None
    near = [f for f in facts if f.group == "computing" and _in_cities(f, q.cities)]
    security = next((f for f in facts if "Information Security" in f.programmes[0]), None)
    closest = (f" The closest degree is {security.programmes[0]} at {_campus_phrase(security)}."
               if security and q.fields[0] == "cyber security" else "")
    return (f"No. {_name(university)}'s published programme list does not include {q.fields[0]}. "
            f"Its BS computing programmes are {_join(_names(near))}.{closest}", near[:1])


def _programme_part(university: str, q: _Question) -> Optional[_Part]:
    name = _name(university)
    facts = _programmes(university, q.fields)
    if not facts:
        return _not_listed(university, q)
    if not q.fields and q.has(r"\bcampus(?:es)?\b") and not q.has(r"\bprogram|\bdegree|\bcourse"):
        cities = list(dict.fromkeys(c for f in facts for c in _cities_of(f)))
        if university == "Air University":
            return None  # the programme sources name only two of its campuses
        return f"{name} lists undergraduate programmes in {_join(cities)}.", facts[:1]

    here = [f for f in facts if _in_cities(f, q.cities)]
    unplaced = [f for f in facts if not _cities_of(f)]
    where = f" in {_join(q.cities, 'or')}" if q.cities else ""
    specific = len(q.fields) == 1 and q.fields[0] not in GROUP_NAMES
    if specific and len(_names(here)) == 1:
        facts = [f for f in facts if f.programmes == here[0].programmes]
        unplaced = []
    single = specific and len(_names(facts)) == 1
    if single:
        title = facts[0].programmes[0]
        if here:
            lead = "Yes. " if q.yes_no else ""
            places = [_campus_phrase(f, q.cities) for f in here]
            placed = [p for p in dict.fromkeys(places) if p]
            text = f"{lead}{name} offers {title}" + (
                f" {'at' if '(' in placed[0] else 'in'} {_join(placed)}."
                if placed else ".")
            others = [c for f in facts for c in _cities_of(f)
                      if q.cities and not any(_city_matches(w, c) for w in q.cities)]
            if others:
                text += f" It is also listed in {_join(dict.fromkeys(others))}."
            if not placed:
                text += " The documents I have do not name the campus."
            return text, here
        if unplaced:
            return (f"{name} lists {title}, but the documents I have do not say whether it runs"
                    f"{where}.", unplaced)
        cities = list(dict.fromkeys(c for f in facts for c in _cities_of(f)))
        if university not in _LIST_FILES:  # no complete campus list, so no "No"
            return (f"I can confirm {name} {title} only in {_join(cities)}. The documents I have "
                    f"do not show it{where}.", facts)
        return (f"No. {name} lists {title} in {_join(cities)}, not{where}.", facts)

    if not here:
        return None
    names = _names(here)
    grouped: dict[str, list[str]] = {}
    for fact in here:
        members = grouped.setdefault(fact.group, [])
        if fact.programmes[0] not in members:
            members.append(fact.programmes[0])
    if len(grouped) == 1:
        group = next(iter(grouped))
        kind = {"computing": "computing ", "engineering": "engineering ", "business": "business "}.get(
            group, "") if q.fields else ""
        text = f"{name} offers {len(names)} {kind}programmes{where}:\n{_bullets(names)}"
        if group == "computing" and university == "NUST":
            text += "\n\nNUST lists Software Engineering and Computer Engineering under engineering."
    else:
        text = f"{name} offers {len(names)} undergraduate programmes{where}:\n" + _bullets(
            f"{GROUP_HEADINGS[g]}: {', '.join(n.removeprefix('BS ') for n in members)}"
            for g, members in grouped.items())
    if q.cities and unplaced:
        count = len(_names(unplaced))
        listed = f": {_join(_names(unplaced))}" if count <= 4 else ""
        text += (f"\n\n{count} more {'is' if count == 1 else 'are'} listed without a campus{listed}.")
    return text, here


# --- Fees ----------------------------------------------------------------------------------

def _charges(q: _Question, fact: Fact, currency: str = "PKR") -> str:
    charges = fact.values.get("charges") or []
    if not charges or len(q.universities) > 2:
        return ""
    return (" Additional charges apply: "
            + _join(f"{currency} {c['amount']:,} {c['name']}" for c in charges) + ".")


def _by_amount(facts: Sequence[Fact]) -> list[tuple[int, list[str]]]:
    grouped: dict[int, list[str]] = {}
    for fact in facts:
        grouped.setdefault(fact.values["amounts"][0]["amount"], []).extend(fact.programmes)
    return sorted(grouped.items(), key=lambda item: -item[0])


def _nust_fee(q: _Question, programmes: Sequence[Fact], facts: Sequence[Fact]) -> Optional[_Part]:
    if q.has(_INTERNATIONAL):
        fact = next((f for f in facts if f.category == "international students"), None)
        if fact is None:
            return None
        amount = fact.values["amounts"][0]["amount"]
        return (f"The NUST tuition fee for international students is USD {amount:,} per year for "
                f"all undergraduate programmes.{_charges(q, fact, 'USD')}", [fact])
    facts = [f for f in facts if f.category == "national students"]
    groups = list(dict.fromkeys(f.group for f in programmes)) if q.fields else []
    chosen = [f for f in facts if not groups or any(f.covers_group(g) for g in groups)]
    if not chosen:
        return None
    if len(chosen) == 1:
        fact = chosen[0]
        names = _names(programmes)
        what = names[0] if len(names) == 1 else fact.values["covers"]
        lead = (f"The NUST {what} tuition fee" if len(names) == 1 else f"The NUST tuition fee for {what}")
        text = (f"{lead} for national students is PKR {fact.values['amounts'][0]['amount']:,} per "
                f"semester for {fact.period}.")
    else:
        text = f"NUST tuition for national students in {chosen[0].period} is:\n" + _bullets(
            f"PKR {f.values['amounts'][0]['amount']:,} per semester for {f.values['covers']}"
            for f in chosen) + "\n\n"
    return (text + _charges(q, chosen[0])).replace("\n\n ", "\n\n"), chosen


def _fast_fee(q: _Question, programmes: Sequence[Fact], facts: Sequence[Fact]) -> Optional[_Part]:
    if q.has(_INTERNATIONAL) or not facts:
        return None
    fact, names = facts[0], _names(programmes)
    what = names[0] if q.fields and len(names) == 1 else "all BBA and BS programmes"
    return (f"The FAST tuition fee for {what} is PKR {fact.values['amounts'][0]['amount']:,} per credit "
            f"hour for {fact.period}, so a semester's bill depends on the credit hours you take."
            f"{_charges(q, fact)}", facts)


def _comsats_fee(q: _Question, programmes: Sequence[Fact], facts: Sequence[Fact]) -> Optional[_Part]:
    if q.has(_INTERNATIONAL):
        return None
    names = _names(programmes) if q.fields else []
    chosen = [f for f in facts if not names or f.programmes[0] in names]
    if not chosen:
        return None
    if len(chosen) == 1:
        fact = chosen[0]
        extra = _join(f"PKR {c['amount']:,} {c['name']}" for c in fact.values["charges"])
        return (f"COMSATS Islamabad charges PKR {fact.values['amounts'][0]['amount']:,} tuition for "
                f"{fact.programmes[0]}. The full admission bill is PKR {fact.values['total']:,}, which "
                f"adds {extra}.", chosen)
    groups = _by_amount(chosen)
    lines = [f"PKR {amount:,}: {', '.join(n.removeprefix('BS ') for n in members)}"
             for amount, members in groups]
    charges = _join(f"PKR {c['amount']:,} {c['name']}" for c in chosen[0].values["charges"])
    return (f"COMSATS Islamabad tuition, as shown in the admission bill, is:\n{_bullets(lines)}\n\n"
            f"The bill also adds {charges}.", [chosen[0], chosen[-1]])


def _au_fee(q: _Question, programmes: Sequence[Fact], facts: Sequence[Fact]) -> Optional[_Part]:
    if q.has(_INTERNATIONAL):
        return None
    islamabad = [f for f in facts if f.campus == "Islamabad"]
    karachi = [f for f in facts if f.campus == "Karachi"]
    only_karachi = "Karachi" in q.cities and "Islamabad" not in q.cities
    pool = karachi if only_karachi else islamabad
    names = _names(programmes) if q.fields else []
    chosen = [f for f in pool if not names or f.programmes[0] in names]
    if not chosen:
        return None
    place = "Air University's Karachi campus" if only_karachi else "Air University Islamabad"
    if len(chosen) <= 2:
        sentences = []
        for fact in chosen:
            per, first = (a["amount"] for a in fact.values["amounts"])
            sentences.append(
                f"{place} charges PKR {per:,} per credit hour for {fact.programmes[0]}, or PKR "
                f"{first:,} for a first semester of {fact.values['credit_hours']} credit hours "
                f"({fact.period}).")
        other = [f for f in karachi if f.programmes == chosen[0].programmes]
        used = list(chosen)
        text = " ".join(sentences)
        if not q.cities and other and len(chosen) == 1:
            text += (f" The Karachi campus page lists PKR {other[0].values['amounts'][1]['amount']:,} for "
                     f"{other[0].values['credit_hours']} credit hours.")
            used.append(other[0])
        return text + _charges(q, chosen[0]), used
    by_group = {p.programmes[0]: p.group for p in find_facts("programme", "Air University")}
    lines, used = [], []
    for group in GROUP_NAMES:
        members = [f for f in chosen if by_group.get(f.programmes[0]) == group]
        if not members:
            continue
        rates = sorted({f.values["amounts"][0]["amount"] for f in members})
        firsts = sorted({f.values["amounts"][1]["amount"] for f in members})
        rate = f"PKR {rates[0]:,}" + (f" to {rates[-1]:,}" if len(rates) > 1 else "")
        first = f"PKR {firsts[0]:,}" + (f" to {firsts[-1]:,}" if len(firsts) > 1 else "")
        lines.append(f"{GROUP_HEADINGS[group]}: {rate} per credit hour ({first} for the first semester)")
        used.append(members[0])
    return f"{place} tuition for {chosen[0].period} is:\n{_bullets(lines)}", used


def _for_campus(kind: str, label: str, university: str, q: _Question,
                write: Callable[[_Question], Optional[_Part]]) -> Optional[_Part]:
    """What ``write`` says, with any campus the figures do not cover named first.

    Figures of another campus follow separately and are marked as reference only.
    """
    facts = find_facts(kind, university)
    covered = {f.campus for f in facts if f.campus}
    missing = [c for c in q.cities if not (
        any(_city_matches(c, known) for known in covered) if covered
        else _city_is_known(university, [c]))]
    if not facts or not missing:
        return write(q)
    rest = tuple(c for c in q.cities if c not in missing)
    part = write(replace(q, cities=rest or (("Islamabad",) if covered else ())))
    if part is None:
        return None
    gap = f"I do not have an official {label} for {_name(university)} in {_join(missing, 'or')}."
    return f"{gap}\n\n{'' if rest else 'For reference only: '}{part[0]}", part[1]


_FEE_WRITERS: dict[str, Callable[[_Question, Sequence[Fact], Sequence[Fact]], Optional[_Part]]] = {
    "NUST": _nust_fee, "FAST-NUCES": _fast_fee, "COMSATS": _comsats_fee, "Air University": _au_fee,
}


def _fee_part(university: str, q: _Question) -> Optional[_Part]:
    programmes = _programmes(university, q.fields)
    if not programmes:
        return _not_listed(university, q)
    here = [f for f in programmes if _in_cities(f, q.cities)]
    if q.fields and q.cities and not here and _city_is_known(university, q.cities) and all(
            _cities_of(f) for f in programmes):
        return _programme_part(university, replace(q, text="does"))
    part = _for_campus("fee", "fee", university, q, lambda question: _FEE_WRITERS[university](
        question, here or programmes, find_facts("fee", university)))
    if part is None:
        return None
    text, facts = part
    asked = re.search(r"(?i)\bper\s+(semester|year|credit\s+hour)\b|\b(annual|yearly)\b", q.text)
    if asked and facts and not q.has(_INTERNATIONAL):
        unit = "year" if asked.group(2) else asked.group(1).lower()
        units = " ".join(a["unit"] for a in facts[0].values["amounts"])
        if unit not in units and not (unit == "semester" and "credit hour" in units):
            text += f" {_name(university)} does not state a total per {unit} in this source."
    return text, facts


def _application_fee_part(university: str, q: _Question) -> Optional[_Part]:
    facts = find_facts("application_fee", university)
    if not facts or q.has(_INTERNATIONAL):
        return None
    fact = facts[0]
    amounts = _join(f"PKR {a['amount']:,} {a['name']}" + (f" ({a['unit']})" if a["unit"] else "")
                    for a in fact.values["amounts"])
    note = f" {fact.values['note']}" if fact.values.get("note") else ""
    return f"{_name(university)} charges a {amounts}.{note}".replace("a PKR", "PKR"), facts


# --- Eligibility ------------------------------------------------------------------------

def _minimum(fact: Fact) -> str:
    ssc, hssc = fact.values.get("ssc_min"), fact.values["hssc_min"]
    if ssc is None:
        return f"at least {hssc}% in FSc"
    if ssc == hssc:
        return f"at least {ssc}% in both Matric and FSc"
    return f"at least {ssc}% in Matric and {hssc}% in FSc"


@dataclass(frozen=True)
class _Marks:
    """Percentages from a message; ``_marks`` completes them with the saved marks."""

    matric: Optional[float] = None
    fsc: Optional[float] = None
    tests: tuple[float, ...] = ()  # entry-test percentages, never used as school marks
    unlabelled: tuple[float, ...] = ()
    invalid: tuple[tuple[float, str], ...] = ()  # outside 0 to 100, with its label
    part1: bool = False  # the FSc percentage is an FSc Part-I result


_MARK_LABELS = (
    ("Matric", r"matric\w*|ssc|o[\s-]?levels?"),
    ("test", r"net|nat|nts|cbt|sat|nu\s+test|(?:entry|entrance|admission)\s*-?\s*test|test"),
    ("FSc", r"f\.?\s?sc|hssc|inter(?:mediate)?|ics|a[\s-]?levels?|fa|part\W{0,3}(?:1|2|i{1,2}|one|two)"),
)
_LABEL_AFTER_RE = re.compile(
    r"\s*(?:(?:marks?|score|percentage)\s+)?(?:(?:in|of|on|for|from|at)\s+)?(?:(?:my|the|an?)\s+)?(?:"
    r"(?:nust|fast|fast-nuces|comsats|au|air\s+university)(?:'s)?\s+)?(?:"
    + "|".join(f"(?P<{name}>{words})" for name, words in _MARK_LABELS) + r")\b", re.IGNORECASE)
_LABEL_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<{name}>{words})" for name, words in _MARK_LABELS) + r")\b", re.IGNORECASE)

_PART1_RE = re.compile(r"\W*part\W{0,3}(?:1|i|one)\b", re.IGNORECASE)


def _profile_marks(profile: StudentProfile) -> tuple[Optional[float], Optional[float]]:
    """Saved Matric and FSc percentages; a value that cannot be a percentage is left out."""
    def percent(obtained: Optional[float], total: Optional[float]) -> Optional[float]:
        if obtained is None or not total or not 0 <= obtained <= total:
            return None
        return obtained / total * 100

    # As in the merit tool, a Part-I result out of 1100 may only carry the default total.
    unclear = profile.fsc_part1_only and profile.fsc_total == SCHEMA_FULL_FSC_TOTAL
    return (percent(profile.matric_obtained, profile.matric_total),
            None if unclear else percent(profile.fsc_obtained, profile.fsc_total))


def _stated_marks(text: str) -> _Marks:
    """Percentages in "Can I apply with 70% in FSc and 65% in Matric?", each with its label.

    "70% in FSc" and "70% FSc" take the label after the number, "FSc 70%" and "my FSc is
    70%" the one before it. A number without a label is not assumed to be FSc.
    """
    found: dict[str, list[float]] = {"Matric": [], "FSc": [], "test": [], "": []}
    invalid: list[tuple[float, str]] = []
    start, part1 = 0, False
    for match in _PERCENT_RE.finditer(text):
        after = _LABEL_AFTER_RE.match(text, match.end())
        before = list(_LABEL_RE.finditer(text, start, match.start()))
        if after and before and not re.match(r"(?i)\s*(?:\w+\s+)?(?:in|of|on|for|from|at)\b", after.group()) and (
                re.fullmatch(r"(?i)[\s:=]*(?:(?:is|was|marks?|score|percentage)[\s:=]*)*",
                             text[before[-1].end():match.start()])):
            after = None  # "FSc 70% matric 45%": the next word belongs to the next number
        label = after or (before[-1] if before else None)
        name = (label.lastgroup or "") if label else ""
        start = after.end() if after else match.end()
        if name == "FSc":
            # "65% in FSc Part 1", "75% in Part-I" or "my FSc Part-I percentage is 75%".
            following = _PART1_RE.match(text, label.end())
            part1 = bool(following or _PART1_RE.match(text, label.start("FSc")))
            if after and following:
                start = following.end()
        value = float(re.sub(r"[\s+]", "", match.group(1)).replace("\u2212", "-").replace("\u2013", "-"))
        if 0 <= value <= 100:
            found[name].append(value)
        else:
            invalid.append((value, name))
    return _Marks(found["Matric"][-1] if found["Matric"] else None,
                  found["FSc"][-1] if found["FSc"] else None,
                  tuple(found["test"]), tuple(found[""]), tuple(invalid), part1)


def _marks(q: _Question) -> _Marks:
    """The percentages in the message; a mark it does not give comes from the saved marks."""
    stated = _stated_marks(q.text)
    matric, fsc = _profile_marks(q.profile)
    if stated.fsc is None and fsc is not None:
        stated = replace(stated, fsc=fsc, part1=q.profile.fsc_part1_only)
    return replace(stated, matric=matric) if stated.matric is None else stated


def states_percentages(text: str, saved: Sequence[str] = ()) -> bool:
    """True when the text gives a Matric or FSc percentage ("65% in FSc Part 1").

    ``saved`` names profile fields taken from the same text: in "480/550 (87%)" the
    percentage adds nothing to the saved marks.
    """
    marks = _stated_marks(text)
    return (marks.matric is not None and "matric_obtained" not in saved) or (
        marks.fsc is not None and "fsc_obtained" not in saved) or any(
        label in ("Matric", "FSc") for _value, label in marks.invalid)


def describe_percentages(text: str) -> str:
    """"65% in FSc Part-I and 70% in Matric", or "" when the text gives neither."""
    marks = _stated_marks(text)
    return _join(f"{_percent(value)} in {name}" for value, name in (
        (marks.fsc, _fsc_name(marks)), (marks.matric, "Matric")) if value is not None)


def invalid_percentage(text: str) -> str:
    """Why a stated percentage cannot be right, or ""."""
    invalid = _stated_marks(text).invalid
    if not invalid:
        return ""
    value, label = invalid[0]
    kind = {"": "", "test": "entry-test "}.get(label, f"{label} ")
    return (f"{_percent(value)} is not a valid {kind}percentage. Please send a value from 0% to "
            "100%, or your marks with the total, for example 800/1100.")


def gives_part1_percentage(text: str) -> bool:
    """True when the text states an FSc Part-I result as a percentage."""
    return _stated_marks(text).part1


def _fsc_name(marks: _Marks) -> str:
    return "FSc Part-I" if marks.part1 else "FSc"


def _personal_eligibility(university: str, q: _Question, facts: Sequence[Fact]) -> Optional[str]:
    """Compare the student's marks with the published minimums, group by group.

    "Yes" is said only when every published minimum is met. A missing mark is asked for,
    and an entry-test score is never used in place of one.
    """
    marks, name = _marks(q), _name(university)
    if marks.invalid:
        return invalid_percentage(q.text)
    if marks.unlabelled:
        return (f"Is {_percent(marks.unlabelled[0])} your FSc, Matric or entry-test percentage? "
                f"{name} sets its minimum on {_asked_marks(facts)}.")
    matric, fsc = marks.matric, marks.fsc
    test_note = (f"{_percent(marks.tests[0])} is an entry-test score, so it does not count towards "
                 f"{name}'s minimum marks in {_asked_marks(facts)}." if marks.tests else "")
    if fsc is None and matric is None:
        if not test_note:
            return None
        rules = "; ".join(_rules(facts))
        return (f"{test_note} {name} asks for: {rules}. What are your {_asked_marks(facts)} "
                "percentages?" if any(f.values.get("ssc_min") for f in facts) else
                f"{test_note} {name} asks for: {rules}. What is your FSc percentage?")

    met: list[Fact] = []
    missed: list[Fact] = []
    unknown: list[Fact] = []
    low: dict[str, None] = {}
    for fact in facts:
        ssc, hssc = fact.values.get("ssc_min"), fact.values["hssc_min"]
        short = (["FSc"] if fsc is not None and fsc < hssc else []) + (
            ["Matric"] if ssc is not None and matric is not None and matric < ssc else [])
        low.update(dict.fromkeys(short))
        incomplete = fsc is None or (ssc is not None and matric is None)
        (missed if short else unknown if incomplete else met).append(fact)
    values = {"FSc": fsc, "Matric": matric}
    if not any(f.values.get("ssc_min") for f in facts):
        values["Matric"] = None  # this university publishes no Matric minimum
    shown = {"FSc": _fsc_name(marks), "Matric": "Matric"}
    have = [f"{_percent(v)} in {shown[k]}" for k, v in values.items() if v is not None]

    sentences = []
    if met:
        sentences.append(f"Yes, {_join(have)} {'meets' if len(have) == 1 else 'meet'} {name}'s "
                         f"minimum for {'; '.join(_rules(met))}.")
    if unknown:
        need, key = ("FSc", "hssc_min") if fsc is None else ("Matric", "ssc_min")
        levels = _join([f"{level}%" for level in sorted({f.values[key] for f in unknown})], "or")
        depends = " (it depends on the programme)" if " or " in levels else ""
        groups = _join(GROUP_NAMES[f.group] for f in unknown)
        lead = (f"{_join(have)} meets {name}'s {'Matric' if fsc is None else 'FSc'} minimum for {groups}, "
                "but you also need" if have else f"For {groups}, {name} asks for")
        sentences.append(f"{lead} at least {levels} in {need}{depends}. What is your {need} percentage?")
    if missed:
        below = _join(f"{_percent(values[k])} in {shown[k]}" for k in low)
        rules = "; ".join(_rules(missed))
        sentences.append(
            f"It is below the minimum for {rules}." if met and len(have) == 1 else
            f"{'No, ' if not met and not unknown else ''}{below} is below {name}'s minimum for {rules}.")
    if met:
        sentences.append(f"You also need {met[0].values['subjects']}." if len(met) == 1
                         else "The required FSc subjects depend on the programme.")
        sentences.append("Meeting the minimum lets you apply; seats are then given on merit.")
    if marks.part1:
        sentences.append("This uses your FSc Part-I marks; your final FSc result must meet the minimum too.")
        if not any(f.values["part1"] for f in find_facts("merit_formula", university)):
            sentences.append(f"{name}'s documents do not say that Part-I marks are accepted, so confirm "
                             "that with the admissions office.")
    if test_note:
        sentences.insert(0, test_note)
    return " ".join(sentences)


def _rules(facts: Sequence[Fact]) -> list[str]:
    """["BS computing programmes (at least 50% in FSc)", ...], programmes grouped by rule."""
    by_rule: dict[str, list[str]] = {}
    for fact in facts:
        by_rule.setdefault(_minimum(fact), []).append(GROUP_NAMES[fact.group])
    return [f"{_join(names)} ({rule})" for rule, names in by_rule.items()]


def _asked_marks(facts: Sequence[Fact]) -> str:
    return "Matric and FSc" if any(f.values.get("ssc_min") for f in facts) else "FSc"


def _eligibility_part(university: str, q: _Question) -> Optional[_Part]:
    facts = find_facts("eligibility", university)
    if q.fields:
        programmes = _programmes(university, q.fields)
        if not programmes:
            return _not_listed(university, q)
        groups = {f.group for f in programmes}
        facts = [f for f in facts if f.group in groups]
    if not facts:
        return None
    if q.has(r"\b(?:can|could|am|will|do)\s+i\b|\bwith\s+[-\u2212\u2013+]?\s?\d|\bi\s+(?:have|got)\b") or (
            states_percentages(q.text) and (not q.yes_no or q.has(r"\b(?:i|my)\b"))):
        personal = _personal_eligibility(university, q, facts)
        if personal:
            return personal, facts
    name = _name(university)
    single = _names(_programmes(university, q.fields)) if q.fields else []
    if len(facts) == 1:
        fact = facts[0]
        what = single[0] if len(single) == 1 else GROUP_NAMES[fact.group]
        text = (f"For {what}, {name} asks for {_minimum(fact)}. Accepted background: "
                f"{fact.values['subjects']}.")
        return " ".join([text, *fact.values["notes"]]), facts
    minimums = {_minimum(f) for f in facts}
    if len(minimums) == 1:
        text = f"{name} asks for {minimums.pop()}. The subjects depend on the programme:\n"
        lines = [f"{GROUP_NAMES[f.group]}: {f.values['subjects']}" for f in facts]
    else:
        text = f"{name}'s minimum marks depend on the programme:\n"
        lines = [f"{GROUP_NAMES[f.group]}: {_minimum(f)}; {f.values['subjects']}" for f in facts]
    shared = [n for n in facts[0].values["notes"] if all(n in f.values["notes"] for f in facts)]
    return (text + _bullets(line[0].upper() + line[1:] for line in lines)
            + ("\n\n" + " ".join(shared) if shared else "")), facts


# --- Merit formula and closing merit ---------------------------------------------------------

def _weights(fact: Fact) -> str:
    v = fact.values
    return f"{v['entry_test']}% {TEST_NAMES[v['test']]}, {v['fsc']}% FSc and {v['matric']}% Matric"


def _formula_part(university: str, q: _Question) -> Optional[_Part]:
    facts = find_facts("merit_formula", university)
    if q.fields and len(facts) > 1:
        groups = {f.group for f in _programmes(university, q.fields)}
        wanted = {g if university != "Air University" or g == "engineering" else "non-engineering"
                  for g in groups}
        facts = [f for f in facts if f.group in wanted] or facts
    if not facts:
        return None
    name = _name(university)
    by_weights: dict[str, list[Fact]] = {}
    for fact in facts:
        by_weights.setdefault(_weights(fact), []).append(fact)
    if len(by_weights) == 1:
        weights, members = next(iter(by_weights.items()))
        covers = "" if len(find_facts("merit_formula", university)) == 1 else (
            f" for {_join(f.values['covers'] for f in members)}")
        text = f"{name} calculates merit{covers} from {weights}."
    else:
        text = f"{name} uses {len(by_weights)} merit formulas:\n" + _bullets(
            f"{(covers := _join(f.values['covers'] for f in members))[0].upper()}{covers[1:]}: {weights}"
            for weights, members in by_weights.items()) + "\n\n"
    if university == "FAST-NUCES":
        text += " Part-I marks count if your Part-II result is not out yet."
    elif university == "NUST":
        text += " FSc Part-I marks are accepted."
    text += " Share your marks if you want me to calculate yours."
    return text.replace("\n\n ", "\n\n"), facts


def _part1_part(university: str, q: _Question) -> Optional[_Part]:
    facts = [f for f in find_facts("merit_formula", university) if f.values["part1"]]
    if not facts:
        return None
    name = _name(university)
    if university == "Air University":  # its FAQ covers registration, not the merit list
        return (f"{'Yes. ' if q.yes_no else ''}You can register with {name} after passing FSc "
                "Part-I. Its pages do not say how Part-I marks count in the merit list, so "
                "confirm that with the admissions office."), facts
    return (f"{'Yes. ' if q.yes_no else ''}{name} accepts your FSc Part-I marks if your Part-II "
            f"result is not out yet."), facts


def closing_figure(fact: Fact) -> str:
    """The figure as printed: the COMSATS list has no percent sign and states no scale."""
    printed = fact.evidence[0].text
    value = f"{fact.values['percent']:.2f}"
    value = value if value in printed else f"{fact.values['percent']:g}"
    return f"{value}%" if f"{value}%" in printed else value


def _closing_part(university: str, q: _Question) -> Optional[_Part]:
    return _for_campus("closing_merit", "closing merit", university, q,
                       lambda question: _closing_figures(university, question))


# Why a published closing merit is not compared with a student's aggregate.
NOT_COMPARABLE = {
    "final": "The list does not say which entry test, merit formula or score scale it used, so it "
             "cannot be compared directly with your aggregate.",
    "first": "It is the first list, not the final closing merit.",
}


def _closing_figures(university: str, q: _Question) -> Optional[_Part]:
    notes = find_facts("closing_note", university)
    if notes:
        return notes[0].values["note"], notes
    facts = find_facts("closing_merit", university)
    if not facts:
        return None
    names = _names(_programmes(university, q.fields or ("computing",)))
    chosen = [f for f in facts if f.programmes[0] in names]
    if not chosen:
        return None
    evening = {f.programmes[0]: f for f in chosen if f.values.get("shift") == "evening"}
    day = [f for f in chosen if f.values.get("shift") != "evening"]
    final = chosen[0].values["list"] == "final"
    caveat = " " + (NOT_COMPARABLE["final"] if final else
                    "It was published on the Islamabad campus website. " + NOT_COMPARABLE["first"])

    def figure(fact: Fact) -> str:
        late = evening.get(fact.programmes[0])
        return closing_figure(fact) + (
            f" (evening: {_percent(late.values['percent'])})" if late else "")

    if len(day) == 1:
        fact = day[0]
        if final:
            text = (f"{fact.programmes[0]} at COMSATS Islamabad closed at {figure(fact)} in "
                    f"{fact.period} (final closing merit).")
        else:
            text = (f"Air University Islamabad's first merit list for {fact.programmes[0]} closed at "
                    f"{figure(fact)} in {fact.period}.")
        return text + caveat, chosen
    place = "COMSATS Islamabad final closing merits" if final else "Air University Islamabad first merit list closings"
    lines = [f"{f.programmes[0]}: {figure(f)}" for f in sorted(day, key=lambda f: -f.values["percent"])]
    return f"{place} for {day[0].period}:\n{_bullets(lines)}" + (f"\n\n{caveat.strip()}" if caveat else ""), chosen


# --- Dates ------------------------------------------------------------------------------

def _left(closes: date, today: date) -> str:
    days = (closes - today).days
    return "today" if days == 0 else "1 day left" if days == 1 else f"{days} days left"


def _campus_dates(q: _Question, fact: Fact) -> Optional[_Part]:
    windows = fact.values["windows"]
    first = next((w for w in windows if not q.cities or w["name"] in q.cities), None)
    if first is None:
        return None
    closes = date.fromisoformat(first["closes"])
    if closes >= q.today:
        text = (f"The last date to apply to COMSATS {first['name']} is {_day(closes)} "
                f"({_left(closes, q.today)}).")
    else:
        text = f"The last date to apply to COMSATS {first['name']} was {_day(closes)}, so it has passed."
    if not q.cities:
        others: dict[str, list[str]] = {}
        for window in windows[1:]:
            others.setdefault(window["closes"], []).append(window["name"])
        text += " Other campuses: " + "; ".join(
            f"{_join(names)} {_day(day)}" for day, names in others.items()) + "."
    return text, [fact]


def _schedule_part(university: str, q: _Question) -> Optional[_Part]:
    fact = next(iter(find_facts("schedule", university)), None)
    if fact is None:
        return None
    name, values = _name(university), fact.values
    asks_deadline = q.has(r"deadline|last\s+date|closing\s+date|apply|application|registration|open|close")
    topic = None if asks_deadline else next(
        (t for t, pattern in (("merit list", r"merit\s+list"), ("classes", r"\bclass(?:es)?\b|\bbegin"),
                              ("test", _TEST_WORDS)) if q.has(pattern)), None)
    if values.get("by_campus"):
        return None if topic else _campus_dates(q, fact)

    milestones = [(date.fromisoformat(m["date"]), m) for m in values["milestones"]]

    def sentence(day: date, item: dict) -> str:
        past = day < q.today
        if item["verb"] == "start":
            plural = re.search(r"\btests\b|\bclasses\b", item["name"])
            verb = "started on" if past else "start on" if plural else "starts on"
        elif past:
            verb = "was on"
        elif day == q.today:
            verb = "is today,"
        else:
            verb = "is due on" if item["name"].endswith("merit list") and "deadline" not in item[
                "name"] else "is on"
        return f"{item['name']} {verb} {_day(day)}"

    if topic:
        found = [sentence(d, m) for d, m in milestones if m["topic"] == topic]
        if not found:
            return None
        text = f"For {name} {fact.period}, {_join(found)}."
    else:
        text = ""
    window = values["windows"][0]
    closes = date.fromisoformat(window["closes"])
    opens = date.fromisoformat(window["opens"]) if window.get("opens") else None
    if closes < q.today:
        status = f"{name} applications for {window['name']} closed on {_day(closes)}."
    elif opens and opens > q.today:
        status = f"{name} registration for {window['name']} opens on {_day(opens)} and closes on {_day(closes)}."
    else:
        status = (f"The last date to register for {name} {window['name']} is {_day(closes)} "
                  f"({_left(closes, q.today)}).")
    if not topic:
        text = status
        upcoming = [sentence(d, m) for d, m in milestones if d >= q.today]
        if upcoming:
            joined = "; ".join(upcoming[:4])
            text += f" {joined[0].upper()}{joined[1:]}."
    elif closes >= q.today:
        text += f" {status}"
    if values.get("later"):
        text += " Later chances: " + _join(f"{w['name']} {w['printed']}" for w in values["later"]) + "."
    if values.get("tentative"):
        text += " NUST marks this schedule as tentative."
    if closes < q.today and not any(d >= q.today for d, _m in milestones):
        text += " The next cycle's dates are not in the documents I have."
    return text, [fact]


# --- Entry tests and scholarships --------------------------------------------------------

def _sections(fact: Fact) -> str:
    return _join(f"{name} ({weight}%)" for name, weight in fact.values["sections"])


def _test_part(university: str, q: _Question) -> Optional[_Part]:
    facts = find_facts("test", university)
    if not facts:
        return None
    background = [f for f in facts if any(
        f.group == g and q.has(p) for g, p in (
            ("ics", r"\bics\b|computer\s+science"), ("pre-engineering", r"pre-?\s?engineering"),
            ("pre-medical", r"pre-?\s?medical"), ("applied", r"applied\s+scien|pre-?\s?medical|bio")))]
    groups = {f.group for f in _programmes(university, q.fields)} if q.fields else set()
    chosen = background or [f for f in facts if any(f.covers_group(g) for g in groups) and f.group] or facts
    wants_subjects = q.has(r"subject|pattern|syllabus|section|composition|mcq|marking|weight|cover|include")
    sentences, used = [], []
    accepted = next((f for f in chosen if f.values.get("accepted")), None)
    if accepted is not None and (not wants_subjects or not accepted.values["sections"]):
        sentences.append(accepted.values["accepted"])
        used.append(accepted)
    with_sections = [f for f in chosen if f.values["sections"]]
    if len(with_sections) == 1:
        fact = with_sections[0]
        sentences.append(f"The {fact.values['name']} for {fact.values['used_for']} covers {_sections(fact)}.")
    elif with_sections:
        name = {"NUST": "NUST NET"}.get(university, with_sections[0].values["name"])
        sentences.append(f"The {name} depends on your background or programme:\n" + _bullets(
            f"{f.values['used_for'][0].upper()}{f.values['used_for'][1:]}: {_sections(f)}"
            for f in with_sections) + "\n\n")
    used += [f for f in with_sections if f not in used]
    sentences += list(dict.fromkeys(n for f in used for n in f.values.get("notes", ())))
    if university == "NUST" and not wants_subjects:
        minimum = find_facts("eligibility", university)[:1]
        if minimum:
            sentences.insert(0, f"To apply on the NET, NUST asks for {_minimum(minimum[0])}.")
            used += minimum
    return " ".join(sentences).replace("\n\n ", "\n\n").strip(), used


def _scholarship_part(university: str, q: _Question) -> Optional[_Part]:
    facts = find_facts("scholarship", university)
    if not facts:
        return None
    values = facts[0].values
    lead = "Yes. " if q.yes_no else ""
    text = f"{lead}{_name(university)} offers:\n{_bullets(values['items'])}"
    return text + (f"\n\n{values['note']}" if values.get("note") else ""), facts


_WRITERS: dict[str, Callable[[str, _Question], Optional[_Part]]] = {
    "programmes": _programme_part,
    "fee": _fee_part,
    "application_fee": _application_fee_part,
    "eligibility": _eligibility_part,
    "formula": _formula_part,
    "part1": _part1_part,
    "closing_merit": _closing_part,
    "schedule": _schedule_part,
    "test": _test_part,
    "scholarship": _scholarship_part,
}
_TOPIC_LABELS = {"programmes": "programme list", "fee": "fee", "application_fee": "application fee",
                 "eligibility": "eligibility rule", "formula": "merit formula",
                 "part1": "rule on FSc Part-I marks",
                 "closing_merit": "closing merit", "schedule": "admission dates",
                 "test": "entry test details", "scholarship": "scholarship details"}
# Known words in a combination the facts do not cover.
_OTHER_SUBJECT_RE = re.compile(
    r"(?i)\bdocuments?\b.{0,25}\b(?:required?|need\w*|submit\w*)\b|\brequired\s+documents?\b")
_QUESTION_RE = re.compile(r"(?i)\?\s*$|^\W*(?:what|which|when|how|where|does|do|is|are|can)\b")


def asks_for_rules(text: str) -> bool:
    """True when "merit" in a question means a rule, date or past figure, not a calculation."""
    if re.search(r"(?i)\b(?:my|mine|calculate|compute)\b|\d\s*(?:/|out\s+of)\s*\d", text):
        return False
    return bool({"formula", "closing_merit", "scholarship", "schedule"} & set(_topics(text)))


def eligibility_summary(university: str, group: str, profile: StudentProfile) -> str:
    """One line for a programme card: the published minimum and whether the marks meet it."""
    fact = next((f for f in find_facts("eligibility", university.replace(" (AU)", ""))
                 if f.group == group), None)
    if fact is None:
        return ""
    rule = _minimum(fact)
    text = f"{rule[0].upper()}{rule[1:]}. Background: {fact.values['subjects']}."
    matric, fsc = _profile_marks(profile)
    ssc, hssc = fact.values.get("ssc_min"), fact.values["hssc_min"]
    if (fsc is not None and fsc < hssc) or (matric is not None and ssc and matric < ssc):
        text += " Your saved marks are below this minimum."
    return text


_FOLLOW_UP_FILLER_RE = re.compile(
    r"(?i)\b(?:and|what|about|how|for|at|in|same|i\s+mean|it\s+is|it's|its|the|is|of|or|also|please"
    r"|university|islamabad)\b|[^\w\s]")


def follow_up(text: str, last_question: str) -> str:
    """"What about FAST?" after a question repeats that question for the named university."""
    rest = correct_spelling(text)
    if not last_question or not any(p.search(rest) for _name, p in UNIVERSITY_PATTERNS):
        return text
    bare = last_question
    for _name, pattern in UNIVERSITY_PATTERNS:
        rest, bare = pattern.sub(" ", rest), pattern.sub(" ", bare)
    if _FOLLOW_UP_FILLER_RE.sub(" ", rest).strip():
        return text
    return f"{re.sub(r'  +', ' ', bare).strip().rstrip('?')} {text.strip().rstrip('?')}?"


def carry_percentages(text: str, last_question: str) -> str:
    """Keep the percentages of the question before this message.

    "70% in Matric" after "What is your Matric percentage?" completes that question, and
    "Can I apply for FAST BSCS?" after "I have 65% in FSc Part 1" uses the 65%. Percentages
    are not saved in the profile, because it needs marks with their total.
    """
    given = describe_percentages(last_question)
    if not given:
        return text
    named = any(p.search(text) for _name, p in UNIVERSITY_PATTERNS)
    if states_percentages(text):
        return text if named else f"{last_question} {text}"
    if named and _topics(text) == ("eligibility",) and not _PERCENT_RE.search(text):
        return f"{text.strip().rstrip('?.')} with {given}?"
    return text


# --- Entry point -----------------------------------------------------------------------------

def answer_from_facts(
    text: str,
    profile: Optional[StudentProfile] = None,
    today: Optional[date] = None,
    university: Optional[str] = None,
) -> Optional[FactAnswer]:
    """A direct answer from verified facts, or None when the documents must be searched.

    ``university`` is the one the conversation is about; it is used only when the message
    names none. A clear question with no university at all gets "Which university?".
    """
    text = correct_spelling(text)
    q = _parse(text, profile or StudentProfile(), today or date.today(), university)
    if not q.topics or _unknown_words(text) or _OTHER_SUBJECT_RE.search(text):
        return None
    if q.has(r"\b(?:morning|evening)\b") and "closing_merit" not in q.topics:
        return None  # the facts have no shift, except for closing merits
    if not q.universities:
        if not _QUESTION_RE.search(text):
            return None
        return FactAnswer("Which university do you mean: NUST, FAST, COMSATS or Air University?",
                          asks_university=True)

    paragraphs: list[str] = []
    used: list[Fact] = []
    missing: list[str] = []
    for name in q.universities:
        unknown_city = q.cities and not _city_is_known(name, q.cities)
        topics = [t for t in q.topics if not unknown_city or t in ("fee", "closing_merit")]
        if not topics:
            missing.append(f"{_name(name)} in {_join(q.cities, 'or')}")
            continue
        for topic in topics:
            part = _WRITERS[topic](name, q)
            if part is None and q.everywhere and topic == "programmes":
                continue
            if part is None:
                missing.append(f"the {_name(name)} {_TOPIC_LABELS[topic]}")
                continue
            paragraphs.append(re.sub(r" +", " ", part[0]).strip())
            used += [f for f in part[1] if f not in used]
    if not paragraphs:
        return None
    if missing:
        paragraphs.append(f"I could not find {_join(missing, 'or')} in the documents I have.")
    citations = tuple(dict.fromkeys(c for fact in used for c in fact.citations))
    evidence = tuple(dict.fromkeys((e.citation, f"{e.label}: {e.text}")
                                   for fact in used for e in fact.evidence))
    # The campus basis stays in the Evidence section; the source line names the main sources.
    shown = tuple(dict.fromkeys(e.citation for fact in used for e in fact.evidence
                                if not e.label.startswith("Campus basis")))
    body = "\n\n".join(paragraphs)
    personal = "eligibility" in q.topics and q.has(r"\bi\b")
    return FactAnswer(f"{body}\n\n{source_line(shown)}", citations, evidence,
                      advisory=personal or "closing_merit" in q.topics)
